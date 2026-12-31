// Browser acceptance fixture: real renderer and layout, controllable query/host observations.
// This module is substituted only by the test Vite server, never the desktop build.
export * from "../../../packages/client-common/src/index"
import { Atom, Registry, Result, useAtomValue } from "@effect-atom/atom-react"
import { Effect, Option, Schema } from "effect"
import { InferenceModelsResponseSchema, SessionId } from "@magnitudedev/sdk"
import { makeSetupModel, servingAllocation, streamingStatus } from "@magnitudedev/client-common/fixtures/model"
import { hardware as makeHardware } from "../hardware/fixtures"
import { useSyncExternalStore } from "react"

const params = new URLSearchParams(location.search)
let phase = params.get('phase') ?? 'loading'
let page = params.get('page') ?? 'models'
const listeners = new Set<() => void>()
const models = ['Qwen3.6 35B-A3B','Gemma 4 26B-A4B','Nemotron 3.5 Lightning 30B-A3B','Qwen3.5 4B','Gemma 4 12B'].map((name,index) => ({...makeSetupModel(true), modelId: `${['qwen','gemma','nemotron','qwen','gemma'][index]}-${index}:gguf:q4`, presentation:{...makeSetupModel(true).presentation,displayName:name}, storageBytes:17800000000, servingState:{...makeSetupModel(false).servingState,assessment:{...makeSetupModel(false).servingState.assessment,residency:{_tag:'Resident' as const,performance:{_tag:'Estimated' as const,samples:[{contextTokens:25000,estimatedTokensPerSecond:66},{contextTokens:50000,estimatedTokensPerSecond:59},{contextTokens:75000,estimatedTokensPerSecond:54},{contextTokens:100000,estimatedTokensPerSecond:49}]}}}}}))
const preferenceModels = models.map((model, index) => ({ ...model,
 explore: Option.map(model.explore, (explore) => ({ ...explore, intelligence: 10 + index * 20 })),
}))
const modelState = {models, preparation:{discovery:{complete:true,modelsFound:5},assessment:{complete:true,settledModels:5,totalModels:5},measurement:{_tag:'Measured' as const}},unsupported:[],hidden:[]}
const servableModels = Schema.decodeUnknownSync(InferenceModelsResponseSchema)({
 object:'list',
 data:models.map((model,index)=>({
  id:model.modelId,name:model.presentation.displayName,description:'',created:0,object:'model',owned_by:'local',context_length:32768,
  architecture:{input_modalities:['text'],output_modalities:['text']},
  top_provider:{context_length:32768,max_completion_tokens:32768},
  supported_parameters:['tools'],
  reasoning:index===0?{mandatory:false,default_enabled:true,default_effort:'medium',supported_efforts:['none','low','medium','high']}:null,
 })),
})
const fixtureSessions = {
 sessions: [
  {id:SessionId.make('chat-1'),title:'Summarize Q3 notes',cwd:'/Users/fixture/notes',time:{created:0,updated:0},messageCount:4,running:false},
  {id:SessionId.make('chat-2'),title:'Compare Metal and Vulkan',cwd:'/Users/fixture/notes',time:{created:0,updated:0},messageCount:2,running:false},
  {id:SessionId.make('chat-3'),title:'Draft release changelog',cwd:'/Users/fixture/notes',time:{created:0,updated:0},messageCount:6,running:false},
 ],
 hasMore:false,
}
const hardware = makeHardware('Apple M4 Max', 64, 16, [{ name: 'Apple M4 Max', memory: 64, shared: true }])
const usePhase = () => useSyncExternalStore(callback => {listeners.add(callback);return()=>listeners.delete(callback)},()=>phase)
const failureModels = () => models.map((model, index) => index !== 0 ? model : {...model, acquisitionState: phase === 'disk-error' ? {_tag:'InstallFailed',failure:{_tag:'InsufficientDiskSpace',requiredBytes:20000000000,availableBytes:5000000000,message:'private diagnostic bytes'}} : {...model.acquisitionState,residencyState:phase === 'load-pending' ? {_tag:'Requested'} : phase === 'memory-error' ? {_tag:'Failed',failure:{_tag:'MemoryShortage',code:'memory_shortage',message:'not enough memory right now: the model requires 32358673408 bytes and 26869900903 bytes are available',retryable:true,shortage:{_tag:'Blocked',requiredBytes:32358673408,availableBytes:26869900903}}} : model.acquisitionState.residencyState}})
// One installed model per memory-related residency state, for visual review of the Models page.
const memoryStateModels = () => models.map((model, index) => ({...model, acquisitionState: {...model.acquisitionState, residencyState:
 index === 0 ? {_tag:'Failed',failure:{_tag:'MemoryShortage',code:'memory_shortage',message:'private diagnostic bytes',retryable:true,shortage:{_tag:'Blocked',requiredBytes:30*2**30,availableBytes:24*2**30}}}
 : index === 1 ? {_tag:'Ready',allocation:{contextWindowTokens:32768,memoryDomains:[{memoryDomainId:'system',modelBytes:18*2**30,contextBytes:1.5*2**30,computeBytes:0.5*2**30,auxiliaryBytes:0}],...servingAllocation,streaming:Option.some(streamingStatus(['system']))}}
 : index === 3 ? {_tag:'Loading',stage:'queued',fraction:0,plannedAllocation:Option.none()}
 : index === 4 ? {_tag:'Stopped',reason:'memory_pressure'}
 : model.acquisitionState.residencyState}}))
export const useCatalogModels = () => {const value=usePhase();if (value === 'memory-states') return Result.success({...modelState,models:memoryStateModels()});if (['memory-error','disk-error','load-pending'].includes(value)) return Result.success({...modelState,models:failureModels()});return value === 'loading' ? Result.initial() : value === 'error' ? Result.fail('offline') : Result.success({...modelState,preparation:{assessment:{complete:!value.startsWith("assessing"),settledModels:value==="assessing"?2:value==="assessing-more"?4:5,totalModels:5}},models:page === "models" ? models : (value === "preference" ? preferenceModels : models).map(model=>({...model,acquisitionState:value.startsWith("optimize-") ? {_tag:"Optimizing",installation:{_tag:"Resolved",installedBytes:2300000000,primaryPath:"/models/fixture.gguf",ownership:"Magnitude"},residencyState:{_tag:"Unloaded"},progress:value === "optimize-preparing" ? {stage:"preparing",completed:0,total:0,device:Option.none()} : {stage:"tuning",completed:Number(value.slice("optimize-tuning-".length)),total:400,device:Option.some({deviceId:"gpu-0",backend:"metal"})}} : value.startsWith("download-") ? {_tag:"Installing",progress:{stage:value === "download-verifying" ? "verifying" : "downloading",bytesPerSecond:value === "download-unknown" ? Option.none() : Option.some(12500000),completedBytes:value === "download-unknown" ? 0 : value === "download-complete" ? 2300000000 : 295000000,totalBytes:value === "download-unknown" ? 0 : 2300000000}} : {_tag:"NotInstalled"}}))})}
export const useLocalModels = () => {const value=usePhase();if (value === 'memory-states') return Result.success({...modelState,models:memoryStateModels()});return value === "loading" ? Result.initial() : value === "error" ? Result.fail("offline") : Result.success(value === "status-ready" ? {...modelState,models:models.map((model,index)=>index === 0 ? {...model,acquisitionState:{...model.acquisitionState,residencyState:{_tag:"Ready",allocation:{contextWindowTokens:4096,memoryDomains:[{memoryDomainId:"system",modelBytes:2300000000,contextBytes:100000000,computeBytes:100000000,auxiliaryBytes:0}],...servingAllocation,streaming:Option.none()}}}} : model)} : modelState,{waiting:value==="refreshing"})}
export const useLocalModelsSelector = <A,>(selector: (state: any) => A) => { const result = useLocalModels(); return Result.isSuccess(result) ? Option.some(selector(result.value)) : Option.none() }
export const useLocalInferenceHardware = () => {const value=usePhase();return value === 'loading' || value === 'hardware-loading' ? Result.initial() : value === 'error' ? Result.fail('offline') : Result.success(hardware,{waiting:value==="refreshing"})}
export const useLocalModelMutations = () => ({ install(){setPhase("download-unknown")},load(){setPhase("load-pending")},stop(){},cancel(){setPhase("ready")},remove(){},dismissFailure(){setPhase("ready")} })
export const useLocalModelCommandStatus = () => ({pending:false,pendingOperations:[],failures:[]})
export const useLocalModelCommandStatuses = () => new Map()
export const useLocalModelStopStatus = () => ({pending:false,failure:Option.none()})
// Hardware budget is intentionally independent of platform-specific fixture domain schemas.
export const targetPhysicalMemoryBytes = () => 68719476736

const registry = Registry.make()
const idle = () => Atom.keepAlive(Atom.make(Result.initial()))
const action = () => Atom.fn(() => Effect.void)
const errorPhase = params.get('phase')
const setting = <A,>(value: A) => Atom.keepAlive(Atom.make({ result: errorPhase === 'error' ? Result.fail('PRIVATE host diagnostics') : Result.success(value) }))
const configurationValues = {
 modelIdleTimeout: { minutes: 60 },
 gpuDevices: { mode: 'automatic', deviceIds: [] },
 memoryLimits: {},
 defaultChatMode: 'full',
 maxToolCallsPerTurn: { maxToolCallsPerTurn: 100 },
 chatInstructions: { instructions: Option.none(), hasSystemPromptOverride: false },
 chatFontSize: { chatFontSize: 'default' },
 onboarding: { onboarding: 'Completed' },
}
const configurationSettings = {
 modelIdleTimeout: setting(configurationValues.modelIdleTimeout),
 gpuDevices: setting(configurationValues.gpuDevices),
 memoryLimits: setting(configurationValues.memoryLimits),
 defaultChatMode: setting(configurationValues.defaultChatMode),
 maxToolCallsPerTurn: setting(configurationValues.maxToolCallsPerTurn),
 chatInstructions: setting(configurationValues.chatInstructions),
 chatFontSize: setting(configurationValues.chatFontSize),
 onboarding: setting(configurationValues.onboarding),
}
const mainPageOf = (value: string) => value === 'chat' || value === 'models' || value === 'connections' ? value : 'models'
export const service: any = {
 page:Atom.keepAlive(Atom.make(page)),
 mainPage:Atom.keepAlive(Atom.make(mainPageOf(page))),
 visit:Atom.keepAlive(Atom.make(0)),
 onboardingPending:Atom.keepAlive(Atom.make(Option.some(false))),
 onboardingDownload:Atom.keepAlive(Atom.make(Option.none())),
 navigate:(value:string)=>Effect.sync(()=>{page=value;registry.set(service.page,value);if(value==='chat'||value==='models'||value==='connections') registry.set(service.mainPage,value)}),
 completeOnboarding:action(),addModelRequest:Atom.keepAlive(Atom.make(Option.none())),clearAddModelRequest:Effect.void,
 notices:Atom.keepAlive(Atom.make([])),dismissNotice:()=>Effect.void,quitFailed:Atom.keepAlive(Atom.make(false)),resolveQuitFailure:action(),retryService:action(),
 readAppearance:Effect.succeed('system'),saveAppearance:()=>Effect.void,clientWindow:params.get('entry') === 'browser' ? Option.none() : Option.some({platform:'darwin'}),openPathDialog:Option.none(),serverPlatform:Option.some('darwin'),
 application:Atom.keepAlive(Atom.make(Result.success({version:1,pid:1,endpoint:'http://127.0.0.1:1',service:{_tag:'Ready',health:{service:'magnitude-acn',version:'0.0.14',revision:1,id:'fixture',pid:1,state:{_tag:'Ready'},rpcVersion:1}},owner:{_tag:'Desktop',tray:{_tag:'Registered'}}}))),
 
}
const session = Atom.make(Result.success(service))
const usage = Atom.keepAlive(Atom.make({result:Result.initial()}))
// Each query reads a writable source, so a refresh recomputes the current fixture value as a refetch would.
const phaseAtom = Atom.keepAlive(Atom.make(phase))
const sourceAt = () => Atom.keepAlive(Atom.make<any>({result:Result.initial()}))
const querySource = () => Atom.keepAlive(Atom.make(get => {
 const current = get(phaseAtom)
 return { result: current === 'error' ? Result.fail('PRIVATE host diagnostics') : Result.initial() }
}))
const sources = { modelStorage: sourceAt(), networkAccess: sourceAt(), machine: sourceAt(), connections: sourceAt(), owner: sourceAt(), health: sourceAt(), folders: sourceAt(), servableModels: sourceAt(), chatDefaults: sourceAt(), huggingFace: sourceAt(), sessions: sourceAt() }
const derived = (source: Atom.Writable<any>) => Atom.keepAlive(Atom.make(get => get(source)))
const queries = Object.fromEntries(Object.entries(sources).map(([key, source]) => [key, derived(source)])) as Record<keyof typeof sources, Atom.Atom<any>>
const client = {runtime:{atom:()=>session,fn:(f:any)=>Atom.fn((input:any)=>f(input))},
 Models:{GetServingUsage:()=>usage,ListServableModels:()=>queries.servableModels,ListModelLocations:()=>queries.folders,GetRecommendations:()=>querySource(),AddHuggingFaceModel:action(),AddModelFolder:action(),CheckHuggingFaceRepository:()=>querySource(),InspectModelCandidate:()=>querySource(),ListContextRungs:()=>querySource(),ListDrafterCandidates:()=>querySource(),RemoveModelFolder:action(),SearchHuggingFaceModels:()=>querySource(),SetModelLocationEnabled:action(),SyncLocalModel:action()},
 Session:{ListSessions:()=>queries.sessions,WatchSession:()=>querySource(),SendMessage:action(),SendNow:action(),WithdrawMessage:action(),StopTurn:action(),SetSessionConfig:action(),RenameSession:action(),RemoveSession:action(),ReadToolOutput:()=>querySource(),ReadBlob:()=>querySource(),ListModelDefaults:()=>queries.chatDefaults,SaveModelDefaults:action(),ClearModelDefaults:action()},
 Configuration:{GetModelStorage:()=>queries.modelStorage,GetNetworkAccess:()=>queries.networkAccess,GetServerMachine:()=>queries.machine,BrowseDirectories:()=>queries.folders,GetModelIdleTimeout:()=>configurationSettings.modelIdleTimeout,SetModelIdleTimeout:action(),GetGpuDevices:()=>configurationSettings.gpuDevices,SetGpuDevices:action(),GetMemoryLimits:()=>configurationSettings.memoryLimits,SetMemoryLimits:action(),GetDefaultChatMode:()=>configurationSettings.defaultChatMode,SetDefaultChatMode:action(),GetMaxToolCallsPerTurn:()=>configurationSettings.maxToolCallsPerTurn,SetMaxToolCallsPerTurn:action(),GetChatInstructions:()=>configurationSettings.chatInstructions,SetChatInstructions:action(),GetChatFontSize:()=>configurationSettings.chatFontSize,SetChatFontSize:action(),GetOnboarding:()=>configurationSettings.onboarding,CompleteOnboarding:action(),SetModelStorage:action(),SetNetworkAccess:action(),RegenerateNetworkApiKey:action()},
 Connections:{WatchHarnessConnections:()=>queries.connections,ConnectHarness:action(),DisconnectHarness:action(),SyncHarnessConnections:action(),DescribeHarnessSetup:()=>querySource()},
 Application:{WatchApplicationOwner:()=>queries.owner,CheckApplicationUpdate:action(),DownloadApplicationUpdate:action(),DiscardApplicationUpdate:action(),InstallApplicationUpdate:action(),InstallApplicationVersion:action(),SetApplicationAutoDownload:action(),SetApplicationUpdatePin:action(),RefreshApplicationUpdateState:action(),SetLaunchAtLogin:action(),RestartApplication:Atom.fn(()=>Effect.fail('PRIVATE host diagnostics')),QuitApplication:action()},
 HuggingFace:{GetHuggingFaceAccount:()=>queries.huggingFace,StartHuggingFaceSignIn:action(),StartHuggingFaceDeviceSignIn:action(),CancelHuggingFaceSignIn:action(),SignOutOfHuggingFace:action()},
 Files:{ListDirectory:()=>querySource(),ListFiles:()=>querySource(),OpenPath:action(),ResolvePath:()=>querySource(),RevealPath:action(),SearchMentions:()=>Atom.keepAlive(Atom.make({result:Result.success({candidates:[]})})),WriteFile:action()},
 Skills:{AddSkillFolder:action(),RemoveSkillFolder:action(),SetSkillFolderEnabled:action(),SetSkillUse:action(),WatchSkills:()=>Atom.keepAlive(Atom.make({result:Result.success({folders:[],skills:[]})}))},
 Connection:{Health:()=>queries.health}}
export const useAgentClient = () => client
export const AgentClientProvider = ({children}:any) => children
// Renderer has its own provider; use this same registry for controlled fixture transitions.
export { registry }
const connections = ['pi','opencode','hermes','openclaw','codex','claude-code','oh-my-pi','cline'].map((id,index)=>({id,name:['Pi','OpenCode','Hermes','OpenClaw','Codex','Claude Code','Oh My Pi','Cline'][index],installed:index<4,managed:false,plugin:Option.none(),inspection:phase==='connection-error'?{_tag:'Unavailable',reason:'private diagnostic'}:{_tag:'Disconnected'},configurationFiles:[]}))
let customVersion: string | null = null
let customUpdates: any = null
export function setUpdateScenario(scenario: { version?: string; updates?: any } | null) {
 customVersion = scenario?.version ?? null
 customUpdates = scenario?.updates ?? null
 setPhase(phase)
}
export function setPhase(value:string) {
 phase=value
 registry.set(phaseAtom, value)
 const result=(data:any)=>value==='loading'?Result.initial():value==='error'?Result.fail('offline'):Result.success(data,{waiting:value==="refreshing"})
 const settingsResult=(data:any)=>phase === 'error' ? Result.fail('PRIVATE host diagnostics') : Result.success(data)
 for (const [key, atom] of Object.entries(configurationSettings)) {
  registry.set(atom as any, { result: settingsResult((configurationValues as Record<string, unknown>)[key]) })
 }
 const activeVersion = customVersion ?? '0.0.14'
 registry.set(service.application, Result.success({version:1,pid:1,endpoint:'http://127.0.0.1:1',service:{_tag:'Ready',health:{service:'magnitude-acn',version:activeVersion,revision:1,id:'fixture',pid:1,state:{_tag:'Ready'},rpcVersion:1}},owner:{_tag:'Desktop',tray:{_tag:'Registered'}}}))
 registry.set(sources.health,{result:result({service:'magnitude-acn',version:activeVersion,revision:1,id:'fixture',pid:1,state:{_tag:'Ready'},rpcVersion:1})})
 registry.set(sources.machine,{result:result({platform:'darwin',identity:{_tag:'Identified',manufacturer:'Apple Inc.',model:'Mac16,5',family:Option.none(),version:Option.none(),formFactor:'Unknown'}})})
 registry.set(sources.connections,{result:result({_tag:'Ready',connections})})
 const defaultUpdates = {preference:{_tag:'Known',autoDownload:true,pinnedVersion:Option.none()},transfer:value==='update-error'?{_tag:'InstallationFailed',version:'0.1.6',message:'private installer diagnostic',explicit:false}:{_tag:'Idle'},check:{_tag:'Idle'},previousVersion:Option.none(),availableVersions:Option.some({_tag:'Idle'}),downgradeMode:Option.some('InPlace')}
 registry.set(sources.owner,{result:result({owner:'Desktop',capabilities:['Updates','LaunchAtLogin','RestartService','Quit'],loginStartup:Option.some({_tag:'Disabled'}),updates:Option.some(customUpdates ?? defaultUpdates)})})
 registry.set(sources.modelStorage,{result:settingsResult({active:'/models',path:errorPhase === 'restart-error' ? '/new-models' : '/models',source:'Default',defaultPath:'/models',warning:Option.none()})})
 const remoteViewer=new URLSearchParams(location.search).get("remote")==="1"
 registry.set(sources.networkAccess,{result:settingsResult(remoteViewer
  ?{enabled:true,bind:Option.none(),requireApiKey:true,apiKey:Option.some("mag-fixture-key-0000000000000000"),interfaces:[{name:"en0",address:"192.168.1.20",kind:"lan"}],port:10100,tls:false,reachableAddresses:["192.168.1.20"],pending:false,warning:Option.none()}
  :{enabled:false,bind:Option.none(),requireApiKey:true,apiKey:Option.none(),interfaces:[],port:10100,tls:false,reachableAddresses:[],pending:false,warning:Option.none()})})
 registry.set(sources.servableModels,{result:result(servableModels)})
 registry.set(sources.sessions,{result:result(fixtureSessions)})
 registry.set(sources.chatDefaults,{result:result({})})
 registry.set(sources.huggingFace,{result:result({_tag:'SignedOut',reason:'NotSignedIn'})})
 registry.set(usage,{result:result({_tag:'Available',dailyActivity:Array.from({length:368},(_,index)=>({date:new Date(Date.UTC(2025,8,14+index)).toISOString().slice(0,10),totalTokens:index%5===0?0:Math.round((Math.sin(index*7)+1)*50000)})),requests:2,inputTokens:100,cachedInputTokens:40,outputTokens:20,totalTokens:120,cachedInputRequests:2,tokensPerSecond:80,timeToFirstTokenMs:125,incompleteRequests:0,recordingFailures:0,speedSamples:2,latencySamples:2,models:[],since:null})})
 for (const listener of listeners) listener()
}
setPhase(phase)
window.loadingFixture={setPhase,setUpdateScenario,Option,navigate:(value:string)=>{page=value;registry.set(service.page,value);if(value==='chat'||value==='models'||value==='connections') registry.set(service.mainPage,value)}}
