import type { Messages } from "./en"

/**
 * Korean. Typed against the source catalogue, so a key can neither be missed
 * nor invented; the catalogue test keeps every placeholder intact.
 */
export const ko: Messages = {
  "settings.title": "설정",
  "settings.section": "설정 섹션",
  "settings.sections": "설정 섹션",
  "settings.back": "뒤로",
  "settings.modelLocations": "모델 위치",
  "settings.couldNotDisplay.title": "이 섹션을 표시할 수 없습니다",
  "settings.couldNotDisplay.description": "다시 시도하거나 다른 설정 섹션으로 전환하세요.",
  "settings.tryAgain": "다시 시도",

  "settings.tab.general": "일반",
  "settings.tab.chat": "채팅",
  "settings.tab.storage": "저장 공간",
  "settings.tab.network": "네트워크",
  "settings.tab.usage": "사용량",
  "settings.tab.about": "정보",

  "settings.theme": "테마",
  "settings.theme.system": "시스템",
  "settings.theme.light": "라이트",
  "settings.theme.dark": "다크",
  "settings.theme.notSaved": "테마가 저장되지 않았습니다",
  "settings.theme.notSaved.description": "이전 화면 설정이 계속 사용됩니다.",
  "settings.theme.unreadable": "저장된 테마를 읽을 수 없었습니다",
  "settings.theme.unreadable.description": "이 창에는 시스템 화면 설정이 사용됩니다.",

  "settings.language": "언어",
  "settings.language.hint": "직접 선택하지 않으면 시스템 언어를 따릅니다.",

  "settings.signOut": "다른 기기에서 로그인됨",
  "settings.signOut.hint": "이 브라우저는 {host}의 Magnitude를 제어합니다.",
  "settings.signOut.action": "로그아웃",
  "settings.signOut.failed": "로그아웃할 수 없었습니다",
  "settings.signOut.failed.description": "이 기기가 여전히 Magnitude에 연결할 수 있는지 확인한 후 다시 시도하세요.",
}
