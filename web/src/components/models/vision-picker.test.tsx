import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, create } from "react-test-renderer"
import { Option } from "effect"
import { setLanguagePreference, translateUi, type UiTranslator } from "../../i18n/draft"
import { VisionPicker } from "./vision-picker"
import { modelCommandNotice } from "../model-error"
import { transferLabel, downloadContents } from "./data"

beforeEach(() => { vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true) })
afterEach(() => { setLanguagePreference("system"); vi.unstubAllGlobals() })

it("localizes the real vision controls live without changing the selected protocol choice", async () => {
  setLanguagePreference("en")
  const onSelect = vi.fn()
  let root: ReturnType<typeof create>
  await act(async () => { root = create(<VisionPicker projectorBytes={1_000_000_000} onDisk={false}
    selection={{ _tag: "Auto" }} onSelect={onSelect} />) })
  const group = () => root!.root.findByProps({ role: "radiogroup" })
  const buttons = () => root!.root.findAllByProps({ role: "radio" })
  expect(group().props["aria-label"]).toBe("Vision")
  expect(buttons()[0]!.props["aria-checked"]).toBe(true)
  expect(JSON.stringify(root!.toJSON())).toContain("Include vision projector")
  await act(async () => { setLanguagePreference("ko") })
  expect(group().props["aria-label"]).toBe("이미지 인식")
  expect(JSON.stringify(root!.toJSON())).toContain("비전 프로젝터 포함")
  expect(JSON.stringify(root!.toJSON())).toContain("텍스트 전용")
  expect(buttons()[0]!.props["aria-checked"]).toBe(true)
  buttons()[1]!.props.onClick()
  expect(onSelect).toHaveBeenCalledWith({ _tag: "Disabled" })
  await act(async () => { setLanguagePreference("en") })
  expect(group().props["aria-label"]).toBe("Vision")
  buttons()[0]!.props.onClick()
  expect(onSelect).toHaveBeenLastCalledWith({ _tag: "Auto" })
  await act(async () => { root!.unmount() })
})

it("localizes vision errors and transfer labels while preserving bytes, progress and model method", async () => {
  const tr: UiTranslator = (source, params) => translateUi("ko", source, params)
  const failure = { operation: "vision" as const, rejection: Option.none() }
  expect(modelCommandNotice(failure).title).toBe("Vision wasn’t changed")
  expect(modelCommandNotice(failure, tr).title).toBe("이미지 인식 설정이 변경되지 않음")
  const progress = { stage: "downloading" as const, completedBytes: 39, totalBytes: 100, bytesPerSecond: Option.none() }
  expect(transferLabel(progress)).toEqual({ text: "Downloading 39%", fraction: 0.39 })
  expect(transferLabel(progress, tr)).toEqual({ text: "다운로드 중 39%", fraction: 0.39 })
  const quant = { sizeBytes: 4e9, downloadBytes: 6e9, drafterBytes: 1e9, projectorBytes: 1e9 }
  const text = downloadContents({ drafter: { method: "DFlash 2", sizeBytes: 1e9 } }, quant, tr)
  expect(text).toContain("DFlash 2")
  expect(text).toContain("초안 모델")
  expect(text).toContain("비전 프로젝터")
  expect(downloadContents({ drafter: null }, { ...quant, projectorBytes: 0, drafterBytes: 0 }, tr)).toBeNull()
})
