import { UiText } from "../i18n/draft"
import { Component, type ErrorInfo, type ReactNode } from "react"
import { ErrorNotice, NoticeAction } from "./error-notice"

export interface ErrorBoundaryProps {
  readonly title: string
  readonly description: string
  readonly actionLabel?: string
  readonly onReset?: () => void
  readonly resetKey?: string | number
  readonly className?: string
  readonly children: ReactNode
}

interface ErrorBoundaryState {
  readonly failed: boolean
}

/** Catches unhandled render errors so a failing view shows recovery UI instead of blanking the window. */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  override state: ErrorBoundaryState = { failed: false }

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { failed: true }
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("Unhandled render error:", error, info.componentStack)
  }

  override componentDidUpdate(previous: ErrorBoundaryProps): void {
    if (this.state.failed && previous.resetKey !== this.props.resetKey) {
      this.setState({ failed: false })
    }
  }

  private readonly reset = () => {
    if (this.props.onReset) {
      this.props.onReset()
    } else {
      this.setState({ failed: false })
    }
  }

  override render(): ReactNode {
    if (!this.state.failed) return this.props.children
    return (
      <div className={this.props.className}>
        <ErrorNotice
          title={this.props.title}
          description={this.props.description}
          actions={<NoticeAction onClick={this.reset}>{this.props.actionLabel ?? <UiText source="Try again" />}</NoticeAction>}
        />
      </div>
    )
  }
}
