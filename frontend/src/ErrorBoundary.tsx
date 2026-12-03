import { Component, type ReactNode } from 'react'

export default class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    console.error(error)
  }

  render() {
    if (this.state.error) {
      return (
        <div className="error" style={{ margin: 16 }}>
          <strong>Something went wrong:</strong> {this.state.error.message}
          <div><button onClick={() => this.setState({ error: null })}>Try again</button></div>
        </div>
      )
    }
    return this.props.children
  }
}
