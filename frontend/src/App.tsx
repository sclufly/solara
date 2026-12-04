import { useState, type ReactNode } from 'react'
import './App.css'
import ErrorBoundary from './ErrorBoundary'
import MapView from './MapView'
import RoutePanel from './RoutePanel'
import { FinishFlagIcon, PinIcon } from './MarkerIcons'
import { END_COLOUR, START_COLOUR } from './theme'
import type { LngLat, RouteResult, Visibility } from './types'

// reference points from geospatial/main.py
const LOCATIONS = [
  { name: 'CN Tower', lat: 43.642017, lon: -79.385882 },
  { name: 'Eaton Centre', lat: 43.652288, lon: -79.379964 },
  { name: 'Distillery District', lat: 43.649939, lon: -79.359469 },
  { name: 'CBC Building', lat: 43.644417, lon: -79.388826 },
]

const ALL_VISIBLE: Visibility = {
  nature: true, elevation: true, shaded: true, fastest: true,
  shadows: true, trees: true, buildings: true, streets: true,
}

function App() {
  const [start, setStart] = useState<LngLat>({ lon: -79.385882, lat: 43.642017 })
  const [end, setEnd] = useState<LngLat>({ lon: -79.379964, lat: 43.652288 })
  const [nextClick, setNextClick] = useState<'start' | 'end'>('start')
  const [time, setTime] = useState('') // empty = now
  const [result, setResult] = useState<RouteResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [visibility, setVisibility] = useState<Visibility>(ALL_VISIBLE)
  const [is3D, setIs3D] = useState(true)

  async function computeRoute() {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch('/api/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_lat: start.lat,
          start_lon: start.lon,
          end_lat: end.lat,
          end_lon: end.lon,
          time: time || null,
        }),
      })
      if (!res.ok) {
        const body = await res.json().catch(() => null)
        throw new Error(body?.detail ?? `${res.status} ${res.statusText}`)
      }
      setResult(await res.json())
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  function handleMapClick(point: LngLat) {
    if (nextClick === 'start') setStart(point)
    else setEnd(point)
    setNextClick(nextClick === 'start' ? 'end' : 'start')
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <h1>SolarA*</h1>
        <p className="muted">
          Click the map to set the <strong>{nextClick}</strong> point, or drag the markers.
        </p>

        <PointInput label="Start" icon={<PinIcon colour={START_COLOUR} height={18} className="legend-icon" />} point={start} onChange={setStart} />
        <PointInput label="End" icon={<FinishFlagIcon colour={END_COLOUR} height={18} className="legend-icon" />} point={end} onChange={setEnd} />

        <details>
          <summary>Preset locations</summary>
          <ul className="presets">
            {LOCATIONS.map(({ name, lat, lon }) => (
              <li key={name}>
                {name}
                <button onClick={() => setStart({ lat, lon })}>Start</button>
                <button onClick={() => setEnd({ lat, lon })}>End</button>
              </li>
            ))}
          </ul>
        </details>

        <label className="field">
          Time (blank = now, Toronto time)
          <input type="datetime-local" value={time} onChange={(e) => setTime(e.target.value)} />
        </label>

        <div className="actions">
          <button className="primary" onClick={computeRoute} disabled={loading}>
            {loading ? 'Computing…' : 'Compute routes'}
          </button>
          <label>
            <input type="checkbox" checked={is3D} onChange={() => setIs3D(!is3D)} /> 3D buildings
          </label>
        </div>

        {error && <p className="error">{error}</p>}
        {result && (
          <ErrorBoundary>
            <RoutePanel result={result} visibility={visibility}
                        onToggle={(key) => setVisibility({ ...visibility, [key]: !visibility[key] })} />
          </ErrorBoundary>
        )}
      </aside>

      <main className="map">
        <ErrorBoundary>
          <MapView result={result} start={start} end={end} visibility={visibility} is3D={is3D}
                   onMapClick={handleMapClick} onStartChange={setStart} onEndChange={setEnd} />
        </ErrorBoundary>
        {loading && <div className="overlay">Computing routes…</div>}
      </main>
    </div>
  )
}

function PointInput({ label, icon, point, onChange }: {
  label: string
  icon: ReactNode
  point: LngLat
  onChange: (point: LngLat) => void
}) {
  return (
    <fieldset className="point">
      <legend>{icon} {label}</legend>
      lat <input type="number" step="any" value={round(point.lat)} onChange={(e) => onChange({ ...point, lat: Number(e.target.value) })} />
      lon <input type="number" step="any" value={round(point.lon)} onChange={(e) => onChange({ ...point, lon: Number(e.target.value) })} />
    </fieldset>
  )
}

const round = (v: number) => Math.round(v * 1e6) / 1e6

export default App
