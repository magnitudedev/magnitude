import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it, vi } from "vitest"
import { ErrorBoundary, type ErrorBoundaryProps } from "./error-boundary"

const baseProps: ErrorBoundaryProps = {
  title: "This section couldn’t be displayed",
  description: "Try again, or switch to another Settings section.",
  resetKey: "usage",
  children: <p>Healthy content</p>,
}

describe("ErrorBoundary", () => {
  it("renders children when healthy", () => {
    const html = renderToStaticMarkup(<ErrorBoundary {...baseProps} />)
    expect(html).toContain("Healthy content")
    expect(html).not.toContain(baseProps.title)
  })

  it("captures errors, logs them to console.error, and renders recovery UI", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {})
    try {
      const boundary = new ErrorBoundary(baseProps)
      const error = new Error("render boom")
      boundary.state = ErrorBoundary.getDerivedStateFromError()
      boundary.componentDidCatch(error, { componentStack: "\n    at BrokenTab" })

      expect(boundary.state).toEqual({ failed: true })
      expect(errorSpy).toHaveBeenCalledWith("Unhandled render error:", error, "\n    at BrokenTab")

      const html = renderToStaticMarkup(<>{boundary.render()}</>)
      expect(html).toContain('role="alert"')
      expect(html).toContain(baseProps.title)
      expect(html).toContain(baseProps.description)
      expect(html).toContain("Try again")
    } finally {
      errorSpy.mockRestore()
    }
  })

  it("resets when resetKey changes and supports custom onReset handlers", () => {
    const boundary = new ErrorBoundary(baseProps)
    boundary.state = { failed: true }
    const setState = vi.fn((next: { readonly failed: boolean }) => {
      boundary.state = next
    })
    boundary.setState = setState as unknown as typeof boundary.setState

    // Same resetKey stays in failed state.
    boundary.componentDidUpdate({ ...baseProps, resetKey: "usage" })
    expect(setState).not.toHaveBeenCalled()

    // Switching tabs changes resetKey and recovers automatically.
    Object.assign(boundary, { props: { ...baseProps, resetKey: "general" } })
    boundary.componentDidUpdate({ ...baseProps, resetKey: "usage" })
    expect(setState).toHaveBeenCalledWith({ failed: false })
    expect(boundary.state).toEqual({ failed: false })

    // Custom onReset (e.g. app-root reload) is invoked when reset runs.
    const onReset = vi.fn()
    const rootBoundary = new ErrorBoundary({ ...baseProps, actionLabel: "Reload", onReset })
    rootBoundary.state = { failed: true }
    const fallback = rootBoundary.render() as { props: { children: { props: { actions: { props: { onClick: () => void } } } } } }
    fallback.props.children.props.actions.props.onClick()
    expect(onReset).toHaveBeenCalledTimes(1)
  })
})
