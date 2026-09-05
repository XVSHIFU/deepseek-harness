import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { AttachmentId } from '@deepseek-ai/dsh-attachment'
import { deepFreeze } from '@deepseek-ai/dsh-util-values'
import LlmRuntime, {
  CONTEXT_WINDOW_EXCEEDED_CODE,
  LOCAL_REQUEST_BUDGET_EXCEEDED_CODE,
  LlmAdapter,
  LlmError,
  ReasoningEffortId,
  createMessage,
  createUserMessage,
} from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmRequestBudgetExceeded,
  LlmResolvedModelInfo,
  PreparedAdapterCall,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'

const STOP: StreamChunk = { type: 'finish', reason: { kind: 'stop' } }
const contexts: Context[] = []

afterEach(async () => {
  for (const ctx of contexts.splice(0)) await ctx.fiber.dispose()
})

class RecordingAdapter extends LlmAdapter {
  readonly dispatched: GenerateOptions[] = []
  iteratorCreations = 0

  stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    this.dispatched.push(options)
    return {
      [Symbol.asyncIterator]: () => {
        this.iteratorCreations += 1
        return (async function* () { yield STOP })()
      },
    }
  }
}

class BudgetAdapter extends RecordingAdapter {
  readonly measured: GenerateOptions[] = []

  constructor(
    private readonly measure: (options: GenerateOptions) => LlmRequestBudgetExceeded | undefined,
  ) {
    super()
  }

  override requestBudget(options: GenerateOptions): LlmRequestBudgetExceeded | undefined {
    this.measured.push(options)
    return this.measure(options)
  }
}

async function setup(adapter: LlmAdapter): Promise<Context> {
  const ctx = new Context()
  contexts.push(ctx)
  await ctx.plugin(LlmRuntime)
  ctx.llm.registerAdapter(['route'], adapter)
  return ctx
}

function request(text = 'hello'): GenerateOptions {
  return {
    provider: 'route',
    model: 'model',
    messages: [createUserMessage({
      content: [{ type: 'text', text }],
      source: { kind: 'plugin', plugin: 'request-budget-test' },
    })],
  }
}

async function collect(stream: AsyncIterable<StreamChunk>): Promise<StreamChunk[]> {
  const chunks: StreamChunk[] = []
  for await (const chunk of stream) chunks.push(chunk)
  return chunks
}

function messageLimit(options: GenerateOptions): LlmRequestBudgetExceeded | undefined {
  return options.messages.length > 1
    ? { dimension: 'messages', actual: options.messages.length, limit: 1 }
    : undefined
}

describe('provider-local request budgets', () => {
  it('keeps adapters without local bounds unchanged for direct and prepared dispatch', async () => {
    const adapter = new RecordingAdapter()
    const ctx = await setup(adapter)
    const options = request()
    expect(adapter.requestBudget(options)).toBeUndefined()
    expect(await collect(ctx.llm.stream(options))).toEqual([STOP])
    const prepared = await ctx.llm.prepareCall(options)
    expect(prepared.requestBudget(options)).toBeUndefined()
    expect(await collect(prepared.stream(options))).toEqual([STOP])
    expect(adapter.dispatched).toHaveLength(2)
    expect(adapter.iteratorCreations).toBe(2)
  })

  it.each(['messages', 'bytes'] as const)('refuses an oversized %s request before stream or iterator construction', async (dimension) => {
    const adapter = new BudgetAdapter(() => ({ dimension, actual: 3, limit: 2 }))
    const ctx = await setup(adapter)
    expect(await collect(ctx.llm.stream(request()))).toEqual([{
      type: 'finish',
      reason: {
        kind: 'error',
        failure: {
          code: LOCAL_REQUEST_BUDGET_EXCEEDED_CODE,
          message: `Local request ${dimension} budget exceeded: 3 exceeds 2`,
        },
      },
    }])
    expect(LOCAL_REQUEST_BUDGET_EXCEEDED_CODE).not.toBe(CONTEXT_WINDOW_EXCEEDED_CODE)
    expect(ctx.llm.providerRetryPolicy('route')).toMatchObject({
      mode: 'normal',
      retryableCodes: expect.not.arrayContaining([LOCAL_REQUEST_BUDGET_EXCEEDED_CODE]),
    })
    expect(adapter.measured).toHaveLength(1)
    expect(adapter.dispatched).toEqual([])
    expect(adapter.iteratorCreations).toBe(0)
  })

  it('checks repeatedly without resolving again or consuming the one-shot dispatch', async () => {
    let resolutions = 0
    const adapter = new class extends BudgetAdapter {
      override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
        resolutions += 1
        return super.resolveModel(provider, model)
      }
    }(messageLimit)
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    const oversized = { ...request(), messages: [...request().messages, ...request().messages] }
    expect(prepared.requestBudget(oversized)).toEqual({ dimension: 'messages', actual: 2, limit: 1 })
    expect(prepared.requestBudget(request())).toBeUndefined()
    expect(prepared.requestBudget(request())).toBeUndefined()
    expect(resolutions).toBe(1)
    expect(adapter.dispatched).toEqual([])
    expect(adapter.iteratorCreations).toBe(0)
    expect(await collect(prepared.stream(request()))).toEqual([STOP])
    expect(adapter.measured).toHaveLength(4)
    expect(() => prepared.stream(request())).toThrow(expect.objectContaining({ code: 'INVALID_PREPARED_CALL' }))
    expect(prepared.requestBudget(request())).toBeUndefined()
    expect(adapter.dispatched).toHaveLength(1)
  })

  it('rejects budget-check config drift without checking or consuming dispatch', async () => {
    const adapter = new BudgetAdapter(messageLimit)
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    expect(() => prepared.requestBudget({ ...request(), model: 'other' }))
      .toThrow(expect.objectContaining({ code: 'INVALID_PREPARED_CALL' }))
    expect(adapter.measured).toEqual([])
    expect(await collect(prepared.stream(request()))).toEqual([STOP])
  })

  it('consumes a dispatch refused at the final budget check, but never creates the stream', async () => {
    const adapter = new BudgetAdapter(() => ({ dimension: 'messages', actual: 2, limit: 1 }))
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    expect(await collect(prepared.stream(request()))).toMatchObject([{
      type: 'finish', reason: { kind: 'error', failure: { code: LOCAL_REQUEST_BUDGET_EXCEEDED_CODE } },
    }])
    expect(() => prepared.stream(request())).toThrow(expect.objectContaining({ code: 'INVALID_PREPARED_CALL' }))
    expect(adapter.dispatched).toEqual([])
    expect(adapter.iteratorCreations).toBe(0)
  })

  it('keeps invalid model config as its original failure before the budget hook', async () => {
    const adapter = new BudgetAdapter(() => ({ dimension: 'bytes', actual: 3, limit: 2 }))
    const ctx = await setup(adapter)
    const options = { ...request(), reasoningEffort: ReasoningEffortId('unsupported') }
    await expect(ctx.llm.prepareCall(options))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_REASONING_EFFORT' })
    expect(await collect(ctx.llm.stream(options))).toMatchObject([{
      type: 'finish', reason: { kind: 'error', failure: { code: 'UNSUPPORTED_REASONING_EFFORT' } },
    }])
    expect(adapter.measured).toEqual([])
    expect(adapter.dispatched).toEqual([])
  })

  it('preserves a budget hook configuration error instead of relabeling it as overflow', async () => {
    const configurationError = new LlmError('request bound config is invalid', 'INVALID_BUDGET_CONFIG')
    const adapter = new BudgetAdapter(() => { throw configurationError })
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    expect(() => prepared.requestBudget(request())).toThrow(configurationError)
    expect(await collect(prepared.stream(request()))).toEqual([{
      type: 'finish', reason: { kind: 'error', failure: configurationError.failure },
    }])
    expect(adapter.dispatched).toEqual([])
  })

  it.each(['direct', 'prepared'] as const)('rechecks %s inputs after late waterfall edits', async (mode) => {
    const adapter = new BudgetAdapter(messageLimit)
    const ctx = await setup(adapter)
    const options = request()
    const prepared = await ctx.llm.prepareCall(options)
    expect(prepared.requestBudget(options)).toBeUndefined()
    ctx.on('llm/stream', async function* (current, next) {
      current.messages = [...current.messages, ...request('late middleware message').messages]
      yield * next()
    })
    const chunks = await collect(mode === 'direct' ? ctx.llm.stream(options) : prepared.stream(options))
    expect(chunks).toMatchObject([{
      type: 'finish', reason: { kind: 'error', failure: { code: LOCAL_REQUEST_BUDGET_EXCEEDED_CODE } },
    }])
    expect(adapter.measured.map(value => value.messages.length)).toEqual([2, 2])
    expect(adapter.dispatched).toEqual([])
    expect(adapter.iteratorCreations).toBe(0)
  })

  it('rejects late prepared config edits before invoking the captured hook', async () => {
    const adapter = new BudgetAdapter(messageLimit)
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    ctx.on('llm/stream', async function* (options, next) {
      options.model = 'changed'
      yield * next()
    })
    expect(await collect(prepared.stream(request()))).toMatchObject([{
      type: 'finish', reason: { kind: 'error', failure: { code: 'INVALID_PREPARED_CALL' } },
    }])
    expect(adapter.measured).toEqual([])
    expect(adapter.dispatched).toEqual([])
  })

  it('uses the retained registration for both measurement and dispatch after HMR', async () => {
    const first = new BudgetAdapter(messageLimit)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    const owner = ctx.plugin(Object.assign((scope: Context) => {
      scope.llm.registerAdapter(['route'], first)
    }, { inject: ['llm'] }))
    await owner
    const prepared = await ctx.llm.prepareCall(request())
    await owner.dispose()
    expect(ctx.llm.listProviders()).toEqual([])
    const second = new BudgetAdapter(() => ({ dimension: 'bytes', actual: 10, limit: 1 }))
    ctx.llm.registerAdapter(['route'], second)
    expect(prepared.requestBudget(request())).toBeUndefined()
    expect(await collect(prepared.stream(request()))).toEqual([STOP])
    expect(first.measured).toHaveLength(2)
    expect(first.dispatched).toHaveLength(1)
    expect(second.measured).toEqual([])
    expect(second.dispatched).toEqual([])
  })

  it('pins direct-call measurement and dispatch across HMR during model resolution', async () => {
    const started = Promise.withResolvers<void>()
    const resolution = Promise.withResolvers<LlmResolvedModelInfo>()
    const first = new class extends BudgetAdapter {
      override resolveModel(): Promise<LlmResolvedModelInfo> {
        started.resolve()
        return resolution.promise
      }
    }(messageLimit)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    const dispose = ctx.llm.registerAdapter(['route'], first)
    const pending = collect(ctx.llm.stream(request()))
    await started.promise
    dispose()
    const second = new BudgetAdapter(() => ({ dimension: 'bytes', actual: 3, limit: 1 }))
    ctx.llm.registerAdapter(['route'], second)
    resolution.resolve({ provider: 'route', id: 'model', name: 'model' })
    expect(await pending).toEqual([STOP])
    expect(first.measured).toHaveLength(1)
    expect(first.dispatched).toHaveLength(1)
    expect(second.measured).toEqual([])
    expect(second.dispatched).toEqual([])
  })

  it('captures the default adapter hook before asynchronous model resolution', async () => {
    const resolution = Promise.withResolvers<LlmResolvedModelInfo>()
    const adapter = new class extends BudgetAdapter {
      override resolveModel(): Promise<LlmResolvedModelInfo> { return resolution.promise }
    }(messageLimit)
    const pending = adapter.prepareCall('route', 'model')
    adapter.requestBudget = () => { throw new Error('replacement hook must not run') }
    resolution.resolve({ provider: 'route', id: 'model', name: 'model' })
    const prepared = await pending
    expect(prepared.requestBudget?.(request())).toBeUndefined()
    expect(adapter.measured).toHaveLength(1)
    expect(adapter.dispatched).toEqual([])
  })

  it.each(['direct', 'prepared'] as const)('keeps a dynamic %s adapter budget and stream in one generation', async (mode) => {
    const checked: number[] = []
    const dispatched: number[] = []
    let generation = 1
    let preparedCall: PreparedAdapterCall | undefined
    const adapter = new class extends RecordingAdapter {
      override requestBudget(): never { throw new Error('unbound hook must not be consulted') }
      override prepareCall(provider: string, model: string): Promise<PreparedAdapterCall> {
        const captured = generation
        preparedCall = {
          model: { provider, id: model, name: model },
          requestBudget: () => { checked.push(captured); return undefined },
          stream: options => { dispatched.push(captured); return super.stream(options) },
        }
        generation += 1
        return Promise.resolve(preparedCall)
      }
    }()
    const ctx = await setup(adapter)
    if (mode === 'prepared') {
      const prepared = await ctx.llm.prepareCall(request())
      expect(prepared.requestBudget(request())).toBeUndefined()
      preparedCall!.requestBudget = () => { throw new Error('replaced hook must not run') }
      await collect(prepared.stream(request()))
      expect(checked).toEqual([1, 1])
    } else {
      await collect(ctx.llm.stream(request()))
      expect(checked).toEqual([1])
    }
    expect(dispatched).toEqual([1])
    expect(generation).toBe(2)
  })

  it('does not fall back to an uncaptured hook when a custom prepared adapter omits it', async () => {
    const adapter = new class extends RecordingAdapter {
      override requestBudget(): never { throw new Error('not part of prepared generation') }
      override prepareCall(provider: string, model: string): Promise<PreparedAdapterCall> {
        return Promise.resolve({ model: { provider, id: model, name: model }, stream: options => super.stream(options) })
      }
    }()
    const ctx = await setup(adapter)
    const prepared = await ctx.llm.prepareCall(request())
    expect(prepared.requestBudget(request())).toBeUndefined()
    expect(await collect(prepared.stream(request()))).toEqual([STOP])
    expect(await collect(ctx.llm.stream(request()))).toEqual([STOP])
  })

  it.each([false, true])('measures final defaults, image projection and foreign replay removal (frozen=%s)', async (frozen) => {
    const adapter = new class extends BudgetAdapter {
      override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
        return Promise.resolve({ provider, id: model, name: model, inputModalities: ['text'], defaultMaxTokens: 5 })
      }
    }(() => undefined)
    const ctx = await setup(adapter)
    const original: GenerateOptions = {
      ...request(),
      system: 'system text',
      tools: [{ name: 'read', description: 'read fixture', parameters: { type: 'object' } }],
      messages: [createUserMessage({
        content: [{ type: 'image', attachment: {
          attachmentId: AttachmentId(`sha256:${'a'.repeat(64)}`),
          mediaType: 'image/png', bytes: 3, width: 1, height: 1,
        } }],
        source: { kind: 'plugin', plugin: 'request-budget-test' },
      }), createMessage({
        role: 'assistant', content: [{ type: 'text', text: 'previous response' }],
        source: { kind: 'model', provider: 'foreign', model: 'old', replayState: { private: 'state' } },
      })],
    }
    const options = frozen ? deepFreeze(original) : original
    expect(await collect(ctx.llm.stream(options))).toEqual([STOP])
    const measured = adapter.measured[0]!
    expect(measured).toBe(adapter.dispatched[0])
    expect(measured.maxTokens).toBe(5)
    expect(measured.system).toBe(original.system)
    expect(measured.tools).toEqual(original.tools)
    expect(measured.messages[0]?.content).toEqual([{
      type: 'text', text: '[image omitted because this model accepts text only; attachment sha256:aaaaaaaa]',
    }])
    expect(measured.messages[1]?.source).toEqual({ kind: 'model', provider: 'foreign', model: 'old' })
    expect(Object.isFrozen(measured)).toBe(frozen)
    expect(original.maxTokens).toBeUndefined()
    expect(original.messages[0]?.content[0]?.type).toBe('image')
    const prepared = await ctx.llm.prepareCall(options)
    expect(() => prepared.requestBudget(options)).toThrow(expect.objectContaining({ code: 'INVALID_PREPARED_CALL' }))
    expect(prepared.requestBudget({ ...options, ...prepared.config })).toBeUndefined()
    expect(adapter.measured[1]).toEqual(measured)
  })
})
