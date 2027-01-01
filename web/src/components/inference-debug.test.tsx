import { renderToStaticMarkup } from "react-dom/server"
import { expect, it } from "vitest"
import { InferenceDebugPanel, LiveInferenceStatus } from "./inference-debug"
import { RemoteAccessProvider } from "../remote-access"

it("shows capture controls, privacy notice and engine log in the native app", () => {
  const html = renderToStaticMarkup(<RemoteAccessProvider access={{ origin: "http://127.0.0.1:10100", canSignIn: false, remote: false }}><InferenceDebugPanel /></RemoteAccessProvider>)
  for (const text of ["Live inference debug", "Start capture", "kept in memory only", "Pause display", "Clear requests", "Engine log"]) expect(html).toContain(text)
})
it("omits capture controls on a remote browser", () => {
  const html = renderToStaticMarkup(<RemoteAccessProvider access={{ origin: "http://192.168.0.16:10100", canSignIn: true, remote: true }}><InferenceDebugPanel /></RemoteAccessProvider>)
  expect(html).toContain("available only on the computer running Magnitude")
  expect(html).not.toContain("Start capture")
})

it("shows loading independently of prompt capture and native rates for an active request", () => {
  const html = renderToStaticMarkup(<LiveInferenceStatus model={{name:"Qwen4",state:"Loading",fraction:0.4}} clock={10000} requests={[]}/>)
  expect(html).toContain("Qwen4")
  expect(html).toContain("40%")
  expect(html).toContain("Model loading progress")
  const active = renderToStaticMarkup(<LiveInferenceStatus model={{name:"Qwen4",state:"Ready"}} clock={10000} requests={[{
    id:"test",path:"/inference/v1/chat/completions",startedAt:0,phase:"generating",model:"Qwen4",engineRequestId:null,
    outputEvents:3,status:200,elapsedMs:null,firstTokenMs:2000,inputTokens:100,outputTokens:21,generationMs:1000,
    progress:null,bodyState:"available",cachedTokens:40,promptTokensPerSecond:50,generationTokensPerSecond:20
  }]}/>)
  for (const text of ["Generating", "50.0 tok/s", "20.0 tok/s", "Generated tokens", "Cached tokens"]) expect(active).toContain(text)
})

it("reports actual activity rather than residency when capture is off", () => {
  const model = {name:"Qwen4",state:"Ready"}
  const base = {id:"active",path:"/inference/v1/chat/completions",startedAt:0,phase:"receiving" as const,model:null,engineRequestId:null,outputEvents:0,status:200,elapsedMs:null,firstTokenMs:null,inputTokens:null,outputTokens:null,generationMs:null,progress:null,bodyState:"unavailable" as const}
  const html = (rows: readonly import("@magnitudedev/sdk").InferenceDebugRow[], count: number) => renderToStaticMarkup(<LiveInferenceStatus model={model} clock={10000} requests={[]} activeRequests={rows} serviceActive={count}/>)
  expect(html([],0)).toContain(">Idle<")
  expect(html([],1)).toContain(">Processing request<")
  expect(html([{...base,progress:{phase:"prefill",completed_tokens:5,total_tokens:10}}],1)).toContain(">Processing prompt<")
  expect(html([{...base,phase:"generating"}],1)).toContain(">Generating<")
  expect(html([],0)).not.toContain("Loaded and ready")
})
