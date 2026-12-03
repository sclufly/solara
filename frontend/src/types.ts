import type { FeatureCollection, MultiLineString, Point, Polygon } from 'geojson'

export type LngLat = { lon: number; lat: number }

export type RouteKey = 'nature' | 'elevation' | 'shaded' | 'fastest'

export type RouteProperties = {
  key: RouteKey
  label: string
  color: string
  width: number
  length_m: number
  n_nodes: number
  shade_pct: number
  tree_pct: number
  elevation_gain_m: number | null
  elevation_loss_m: number | null
}

// response of POST /api/route (geospatial/routing/geojson.py), all in EPSG:4326
export type RouteResult = {
  shadow_time: string
  bounds: [number, number, number, number] // west, south, east, north
  routes: FeatureCollection<MultiLineString, RouteProperties>
  shadows: FeatureCollection<Polygon>
  buildings: FeatureCollection<Polygon, { height: number }>
  trees: FeatureCollection<Polygon>
  streets: FeatureCollection
  points: FeatureCollection<Point, { role: 'start' | 'end' }>
}

export type ContextLayer = 'shadows' | 'trees' | 'buildings' | 'streets'

export type Visibility = Record<RouteKey | ContextLayer, boolean>
