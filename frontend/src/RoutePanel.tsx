import { ROUTE_ORDER } from './MapView'
import { ROUTE_COLOURS } from './theme'
import type { ContextLayer, RouteProperties, RouteResult, Visibility } from './types'

const CONTEXT_LAYERS: { key: ContextLayer; label: string; swatch: string }[] = [
  { key: 'shadows', label: 'Shadows', swatch: 'rgba(14, 50, 107, 0.35)' },
  { key: 'trees', label: 'Tree canopy', swatch: 'rgba(63, 143, 63, 0.45)' },
  { key: 'buildings', label: 'Buildings', swatch: '#c7c7c7' },
  { key: 'streets', label: 'Streets', swatch: '#9c9c9c' },
]

type Props = {
  result: RouteResult
  visibility: Visibility
  onToggle: (key: keyof Visibility) => void
}

export default function RoutePanel({ result, visibility, onToggle }: Props) {
  const routes = new Map(result.routes.features.map((f) => [f.properties.key, f.properties]))
  const listed = [...ROUTE_ORDER].reverse().flatMap((key) => routes.get(key) ?? [])

  return (
    <section className="panel">
      <h2>Routes</h2>
      <p className="muted">Shadows at {formatTime(result.shadow_time)}</p>
      {listed.map((route) => (
        <label key={route.key} className="route">
          <input type="checkbox" checked={visibility[route.key]} onChange={() => onToggle(route.key)} />
          <span className="swatch line" style={{ background: ROUTE_COLOURS[route.key] }} />
          <span>
            <strong>{route.label}</strong>
            <span className="stats">{summary(route)}</span>
          </span>
        </label>
      ))}

      <h2>Layers</h2>
      {CONTEXT_LAYERS.map(({ key, label, swatch }) => (
        <label key={key} className="layer">
          <input type="checkbox" checked={visibility[key]} onChange={() => onToggle(key)} />
          <span className="swatch" style={{ background: swatch }} />
          {label}
        </label>
      ))}
    </section>
  )
}

function summary(r: RouteProperties): string {
  let text = `${r.length_m.toFixed(0)} m · ${r.shade_pct.toFixed(1)}% shade · ${r.tree_pct.toFixed(1)}% tree cover`
  if (r.elevation_gain_m !== null && r.elevation_loss_m !== null) {
    text += ` · +${r.elevation_gain_m.toFixed(0)} m / −${r.elevation_loss_m.toFixed(0)} m`
  }
  return text
}

function formatTime(iso: string): string {
  // shown in Toronto time
  return new Date(iso).toLocaleString('en-CA', {
    timeZone: 'America/Toronto', year: 'numeric', month: 'short', day: 'numeric',
    hour: 'numeric', minute: '2-digit', timeZoneName: 'short',
  })
}
