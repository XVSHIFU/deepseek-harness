import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import { mountAgentLoopTestDependencies } from '@deepseek-ai/dsh-agent-loop-testkit'
import BasicCompactionEngine from '@deepseek-ai/dsh-compaction-basic'
import type { BasicCompactionConfig } from '@deepseek-ai/dsh-compaction-basic'
import {
  createMessage, createUserMessage, createToolResultMessage, LlmAdapter, LlmError, ToolCallId,
  LOCAL_REQUEST_BUDGET_EXCEEDED_CODE,
} from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, LlmRequestBudgetExceeded, StreamChunk } from '@deepseek-ai/dsh-llm'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import TokenMeter from '@deepseek-ai/dsh-token-meter'
import { toolPairingBalancedAfter } from '@deepseek-ai/dsh-compaction'
import { defineContentToolFixture } from '@deepseek-ai/dsh-tools'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { SummarizationInput } from '@deepseek-ai/dsh-compaction-basic/src/summarizer.ts'

const contexts: Context[] = []
afterEach(async () => {
  await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose()))
})

/** The only mock: deterministic model output and complete serialized request pricing. */
class BudgetAdapter extends LlmAdapter {
  readonly requests: GenerateOptions[] = []
  readonly rejected: GenerateOptions[] = []
  summaryError = false
  duringSummary: (() => void) | undefined
  callTool = false
  private toolCalled = false

  constructor(readonly maxMessages = 24, readonly maxBytes = Infinity) { super() }

  override requestBudget(options: GenerateOptions): LlmRequestBudgetExceeded | undefined {
    const bytes = Buffer.byteLength(JSON.stringify({
      system: options.system, tools: options.tools, messages: options.messages,
    }), 'utf8')
    const exceeded: LlmRequestBudgetExceeded | undefined = options.messages.length > this.maxMessages
      ? { dimension: 'messages', actual: options.messages.length, limit: this.maxMessages }
      : bytes > this.maxBytes ? { dimension: 'bytes', actual: bytes, limit: this.maxBytes } : undefined
    if (exceeded !== undefined) this.rejected.push(options)
    return exceeded
  }

  override resolveModel(provider: string, model: string) {
    return Promise.resolve({ provider, id: model, name: model, context: { contextWindow: 1_000_000 } })
  }

  override async * stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    this.requests.push(options)
    if (options.purpose === 'compaction') {
      this.duringSummary?.()
      if (this.summaryError) throw new LlmError('summary unavailable', 'SERVER')
    } else if (this.callTool && !this.toolCalled) {
      this.toolCalled = true
      yield { type: 'block-start', index: 0, blockType: 'tool-call' }
      yield { type: 'block-end', index: 0, block: {
        type: 'tool-call', id: ToolCallId('read-budget'), name: 'read', arguments: '{}',
      } }
      yield { type: 'finish', reason: { kind: 'tool-calls' } }
      return
    }
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'block-end', index: 0, block: {
      type: 'text', text: options.purpose === 'compaction' ? 'CHECKPOINT' : 'completed',
    } }
    yield { type: 'finish', reason: { kind: 'stop' } }
  }
}

function history(turns = 15, text = 'short history '.repeat(12)): Session {
  const session = Session.create(SessionId('budget-history'))
  for (let turn = 1; turn <= turns; turn += 1) {
    session.append('turn/start', { turn })
    session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: `${turn}: ${text}` }], source: { kind: 'user' },
    }), { surfaceOp: 'append' })
    session.append('step/start', { turn, step: 1 })
    session.append('assistant/message', { turn, step: 1, message: createMessage({
      role: 'assistant', content: [{ type: 'text', text }],
      source: { kind: 'model', provider: 'budget', model: 'budget' },
    }) }, { surfaceOp: 'append' })
    session.append('step/end', { turn, step: 1 })
    session.append('turn/end', { turn, reason: { kind: 'completed' } })
  }
  return session
}

async function harness(
  adapter: BudgetAdapter, seed = history(), config: BasicCompactionConfig = {},
  engine: typeof BasicCompactionEngine = BasicCompactionEngine,
) {
  const ctx = new Context()
  contexts.push(ctx)
  await mountAgentLoopTestDependencies(ctx)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })
  await ctx.plugin(TokenMeter)
  ctx.llm.registerAdapter(['budget'], adapter)
  await ctx.plugin(engine, { ...config, thresholdRatio: 1 })
  const { agent } = await ctx.agentLoop.createAgent(ctx, {
    sessionId: SessionId('budget-agent'), seed: seed.snapshotEvents(),
    agentOptions: { provider: 'budget', model: 'budget' },
  })
  return { ctx, agent }
}

describe('local request budget recovery through the real agent loop', () => {
  it('shortens the summary prefix for many short turns and dispatches only the rebuilt request', async () => {
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter)
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction', undefined])
    expect(adapter.requests.every(request => request.messages.length <= 24)).toBe(true)
    const events = agent.session.snapshotEvents()
    const summary = events.find(event => event.type === 'compaction/summary')!
    expect(summary.data.shadowedSeqs).toHaveLength(23)
    expect(toolPairingBalancedAfter(agent.session, agent.session.surface.nodes[0]!)).toBe(true)
    expect(JSON.stringify(adapter.requests[1]!.messages)).toContain('CHECKPOINT')
    expect(JSON.stringify(adapter.requests[1]!.messages)).toContain('continue')
    expect(events.at(-1)).toMatchObject({ type: 'turn/end', data: { reason: { kind: 'completed' } } })
  })

  it.each([{ auto: false }, { maxRequestBudgetCompactions: 0 }])('disables recovery with %j', async (config) => {
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter, history(), config)
    const surface = [...agent.session.surface.nodes]
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests).toEqual([])
    expect(agent.session.surface.nodes.slice(0, -1)).toEqual(surface)
    expect(agent.session.snapshotEvents().some(event => event.type === 'compaction/start')).toBe(false)
    expect(JSON.stringify(agent.session.snapshotEvents().at(-1))).toContain(LOCAL_REQUEST_BUDGET_EXCEEDED_CODE)
  })

  it('preserves the original local error and surface after summary failure', async () => {
    const adapter = new BudgetAdapter()
    adapter.summaryError = true
    const { agent } = await harness(adapter)
    const generation = agent.session.surface.replaceGeneration
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction'])
    expect(agent.session.surface.replaceGeneration).toBe(generation)
    expect(agent.session.snapshotEvents().findLast(event => event.type === 'compaction/end')?.data)
      .toMatchObject({ error: expect.stringContaining('summary unavailable') })
    expect(JSON.stringify(agent.session.snapshotEvents().at(-1))).toContain(LOCAL_REQUEST_BUDGET_EXCEEDED_CODE)
  })

  it('stops after the configured compaction count when one legal prefix cannot make the final request fit', async () => {
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter, history(30), { maxRequestBudgetCompactions: 1 })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction'])
    expect(agent.session.surface.replaceGeneration).toBe(1)
    expect(JSON.stringify(agent.session.snapshotEvents().at(-1))).toContain(LOCAL_REQUEST_BUDGET_EXCEEDED_CODE)
  })

  it('allows exactly the routed model policy count before a rebuilt request succeeds', async () => {
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter, history(30), {
      maxRequestBudgetCompactions: 1,
      modelPolicies: [{ provider: 'budget', model: 'budget', maxRequestBudgetCompactions: 2 }],
    })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()
    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction', 'compaction', undefined])
    expect(agent.session.surface.replaceGeneration).toBe(2)
    expect(agent.session.snapshotEvents().at(-1)).toMatchObject({ data: { reason: { kind: 'completed' } } })
  })

  it('dispatches no summary when even its fixed instruction does not fit', async () => {
    const adapter = new BudgetAdapter(24, 500)
    const { agent } = await harness(adapter)
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests).toEqual([])
    expect(agent.session.surface.replaceGeneration).toBe(0)
    expect(agent.session.snapshotEvents().findLast(event => event.type === 'compaction/end')?.data)
      .toMatchObject({ error: expect.stringContaining('request budget') })
    expect(JSON.stringify(agent.session.snapshotEvents().at(-1))).toContain(LOCAL_REQUEST_BUDGET_EXCEEDED_CODE)
  })

  it('prices escaped new input and preserves it verbatim in the rebuilt request', async () => {
    const adapter = new BudgetAdapter(256, 8_000)
    const { agent } = await harness(adapter, history(2, 'old history '.repeat(160)))
    const input = '\\"\n界'.repeat(200)
    agent.followup(createUserMessage({ content: [{ type: 'text', text: input }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.rejected.some(request => request.purpose !== 'compaction')).toBe(true)
    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction', undefined])
    expect(adapter.requests[1]!.messages.at(-1)?.content).toEqual([{ type: 'text', text: input }])
    expect(agent.session.snapshotEvents().at(-1)).toMatchObject({ data: { reason: { kind: 'completed' } } })
  })

  it('keeps the real tool call/result pair intact after a large result forces recovery', async () => {
    const adapter = new BudgetAdapter(256, 10_000)
    adapter.callTool = true
    const { ctx, agent } = await harness(adapter, history(2, 'old history '.repeat(130)))
    const toolText = 'tool-result '.repeat(330)
    ctx.tools.register(defineContentToolFixture({
      name: 'read', description: 'read a fixture', parameters: {},
      async execute() { return [{ type: 'text', text: toolText }] },
    }))
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'read the fixture' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests.map(request => request.purpose)).toEqual([undefined, 'compaction', undefined])
    const events = agent.session.snapshotEvents()
    expect(events.filter(event => event.type === 'tool/call')).toHaveLength(1)
    expect(events.filter(event => event.type === 'tool/result')).toHaveLength(1)
    const resumed = adapter.requests.at(-1)!.messages
    expect(resumed.at(-2)?.content).toEqual([{
      type: 'tool-call', id: ToolCallId('read-budget'), name: 'read', arguments: '{}',
    }])
    expect(resumed.at(-1)?.content).toEqual([{
      type: 'tool-result', toolCallId: ToolCallId('read-budget'), content: [{ type: 'text', text: toolText }], isError: false,
    }])
    expect(events.at(-1)).toMatchObject({ data: { reason: { kind: 'completed' } } })
  })

  it('does not publish a checkpoint or retry after cancellation during the summary', async () => {
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter)
    adapter.duringSummary = () => agent.cancel({ kind: 'user' })
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction'])
    expect(agent.session.surface.replaceGeneration).toBe(0)
    expect(agent.session.snapshotEvents().filter(event => event.type === 'compaction/summary')).toEqual([])
    expect(agent.session.snapshotEvents().filter(event => event.type === 'compaction/end')).toHaveLength(1)
  })

  it('does not commit when cancellation lands between summary completion and region commit', async () => {
    let generationAtCancellation: number | undefined
    class CancelAfterSummaryEngine extends BasicCompactionEngine {
      protected override async summarize(input: SummarizationInput, owner: Agent, signal?: AbortSignal) {
        const result = await super.summarize(input, owner, signal)
        expect(signal?.aborted).toBe(false)
        // The first job lets a summarizer wrapper resume; the second cancels
        // before the region's final continuation, without relying on timers.
        queueMicrotask(() => queueMicrotask(() => {
          generationAtCancellation = owner.session.surface.replaceGeneration
          owner.cancel({ kind: 'user' })
        }))
        return result
      }
    }
    const adapter = new BudgetAdapter()
    const { agent } = await harness(adapter, history(), {}, CancelAfterSummaryEngine)
    const surface = [...agent.session.surface.nodes]
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(generationAtCancellation).toBe(0)
    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction'])
    expect(agent.session.surface.replaceGeneration).toBe(0)
    expect(agent.session.surface.nodes.slice(0, -1)).toEqual(surface)
    const events = agent.session.snapshotEvents()
    expect(events.filter(event => event.type === 'compaction/summary')).toEqual([])
    expect(events.filter(event => event.type === 'compaction/end')).toHaveLength(1)
    expect(events.at(-1)).toMatchObject({ type: 'turn/end', data: { reason: { kind: 'aborted' } } })
  })

  it('shortens a manual selection and reports only its actual committed range', async () => {
    const adapter = new BudgetAdapter()
    const { ctx, agent } = await harness(adapter, history(), { auto: false })
    const original = [...agent.session.surface.nodes]
    const result = await ctx.compaction.compactNow(agent, new AbortController().signal)

    expect(adapter.requests.map(request => request.purpose)).toEqual(['compaction'])
    expect(result?.shadowedSeqs).toEqual(original.slice(0, 23))
    expect(result?.shadowedRange).toEqual({ start: original[0], end: original[22] })
    expect(agent.session.surface.nodes.slice(1)).toEqual(original.slice(23))
  })

  it('rejects manual summary envelopes that do not fit without changing the surface', async () => {
    const adapter = new BudgetAdapter(24, 500)
    const { ctx, agent } = await harness(adapter, history(), { auto: false })
    const original = [...agent.session.surface.nodes]
    await expect(ctx.compaction.compactNow(agent, new AbortController().signal)).rejects.toMatchObject({ code: 'summary' })
    expect(adapter.requests).toEqual([])
    expect(agent.session.surface.nodes).toEqual(original)
    expect(agent.session.snapshotEvents().findLast(event => event.type === 'compaction/end')?.data)
      .toMatchObject({ error: expect.stringContaining('no balanced prefix fits') })
  })

  it('uses a subclass summary budget hook for its actual custom envelope', async () => {
    class CustomSummaryEngine extends BasicCompactionEngine {
      private customInput(input: SummarizationInput): SummarizationInput {
        return { ...input, system: 'custom summary framing '.repeat(500) }
      }
      protected override summarizationRequestBudget(input: SummarizationInput, owner: Agent, signal?: AbortSignal) {
        return super.summarizationRequestBudget(this.customInput(input), owner, signal)
      }
      protected override summarize(input: SummarizationInput, owner: Agent, signal?: AbortSignal) {
        return super.summarize(this.customInput(input), owner, signal)
      }
    }
    const adapter = new BudgetAdapter(24, 8_000)
    const { ctx, agent } = await harness(adapter, history(), { auto: false }, CustomSummaryEngine)
    await expect(ctx.compaction.compactNow(agent, new AbortController().signal)).rejects.toMatchObject({ code: 'summary' })
    expect(adapter.requests).toEqual([])
    expect(adapter.rejected.every(request => request.system?.startsWith('custom summary framing'))).toBe(true)
    expect(agent.session.surface.replaceGeneration).toBe(0)
  })

  it('refuses to split a single complete tool pair to squeeze it into a summary', async () => {
    const seed = Session.create(SessionId('one-indivisible-pair'))
    const callId = ToolCallId('indivisible')
    seed.append('turn/start', { turn: 1 })
    seed.append('step/start', { turn: 1, step: 1 })
    seed.append('assistant/message', { turn: 1, step: 1, message: createMessage({
      role: 'assistant', content: [{ type: 'tool-call', id: callId, name: 'read', arguments: '{}' }],
      source: { kind: 'model', provider: 'budget', model: 'budget' },
    }) }, { surfaceOp: 'append' })
    seed.append('tool/call', { turn: 1, step: 1, callId, name: 'read', arguments: '{}' })
    seed.append('tool/result', { turn: 1, step: 1, message: createToolResultMessage({
      callId, content: [{ type: 'text', text: 'large complete result '.repeat(100) }], isError: false,
    }) }, { surfaceOp: 'append' })
    seed.append('step/end', { turn: 1, step: 1 })
    seed.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    const adapter = new BudgetAdapter(2)
    const { agent } = await harness(adapter, seed)
    const original = [...agent.session.surface.nodes]
    agent.followup(createUserMessage({ content: [{ type: 'text', text: 'continue' }], source: { kind: 'user' } }))
    await agent.whenIdle()

    expect(adapter.requests).toEqual([])
    expect(agent.session.surface.nodes.slice(0, -1)).toEqual(original)
    expect(adapter.rejected.filter(request => request.purpose === 'compaction')
      .map(request => request.messages.length)).toEqual([3])
    expect(agent.session.snapshotEvents().findLast(event => event.type === 'compaction/end')?.data)
      .toMatchObject({ error: expect.stringContaining('no balanced prefix fits') })
  })

  it('revalidates the selected span after asynchronous budget preparation before any summary dispatch', async () => {
    class ChangedDuringBudgetEngine extends BasicCompactionEngine {
      protected override async summarizationRequestBudget(input: SummarizationInput, owner: Agent, signal?: AbortSignal) {
        const result = await super.summarizationRequestBudget(input, owner, signal)
        const first = owner.session.surface.nodes[0]!
        owner.session.append('user/message', createUserMessage({
          content: [{ type: 'text', text: 'concurrent replacement' }],
          source: { kind: 'plugin', plugin: 'test-concurrent-writer' },
        }), { surfaceOp: { op: 'replace', start: first, end: first }, sourceEventSeqs: [first] })
        return result
      }
    }
    const adapter = new BudgetAdapter()
    const { ctx, agent } = await harness(adapter, history(), { auto: false }, ChangedDuringBudgetEngine)
    await expect(ctx.compaction.compactNow(agent, new AbortController().signal)).rejects.toMatchObject({ code: 'changed' })
    expect(adapter.requests).toEqual([])
    expect(agent.session.snapshotEvents().filter(event => event.type === 'compaction/summary')).toEqual([])
    expect(agent.session.surface.replaceGeneration).toBe(1)
  })
})
