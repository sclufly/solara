import { useState } from 'react'

// reference points from geospatial/main.py
const LOCATIONS = [
  { name: 'CN Tower', lat: 43.642017, lon: -79.385882 },
  { name: 'Eaton Centre', lat: 43.652288, lon: -79.379964 },
  { name: 'Distillery District', lat: 43.649939, lon: -79.359469 },
  { name: 'CBC Building', lat: 43.644417, lon: -79.388826 },
]

function App() {
  // CN Tower -> Eaton Centre
  const [startLat, setStartLat] = useState(43.642017)
  const [startLon, setStartLon] = useState(-79.385882)
  const [endLat, setEndLat] = useState(43.652288)
  const [endLon, setEndLon] = useState(-79.379964)
  const [time, setTime] = useState('') // empty = now
  const [plotUrl, setPlotUrl] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function computeRoute() {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch('/api/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_lat: startLat,
          start_lon: startLon,
          end_lat: endLat,
          end_lon: endLon,
          time: time || null,
        }),
      })
      if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`)
      if (plotUrl) URL.revokeObjectURL(plotUrl)
      setPlotUrl(URL.createObjectURL(await res.blob()))
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <h1>SolarA*</h1>
      <p>Locations (lat, lon):</p>
      <ul>
        {LOCATIONS.map(({ name, lat, lon }) => (
          <li key={name}>{name}: {lat}, {lon}</li>
        ))}
      </ul>
      <p>
        Start lat <input type="number" step="any" value={startLat} onChange={(e) => setStartLat(Number(e.target.value))} />
        {' '}lon <input type="number" step="any" value={startLon} onChange={(e) => setStartLon(Number(e.target.value))} />
      </p>
      <p>
        End lat <input type="number" step="any" value={endLat} onChange={(e) => setEndLat(Number(e.target.value))} />
        {' '}lon <input type="number" step="any" value={endLon} onChange={(e) => setEndLon(Number(e.target.value))} />
      </p>
      <p>
        Time (blank = now) <input type="datetime-local" value={time} onChange={(e) => setTime(e.target.value)} />
      </p>
      <button onClick={computeRoute} disabled={loading}>
        {loading ? 'Computing…' : 'Compute route'}
      </button>
      {error && <p>{error}</p>}
      {plotUrl && <img src={plotUrl} alt="Route plot" style={{ maxWidth: '100%' }} />}
    </div>
  )
}

export default App
