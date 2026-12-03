import { setWorkerUrl } from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url'
import { useEffect, useRef } from 'react'
import Map, { Layer, Marker, NavigationControl, Source, type MapLayerMouseEvent, type MapRef } from 'react-map-gl/maplibre'
import type { LngLat, RouteKey, RouteResult, Visibility } from './types'

setWorkerUrl(workerUrl)

const BASEMAP_STYLE ='https://tiles.openfreemap.org/styles/positron'
const PITCH_3D = 50

export const ROUTE_ORDER: RouteKey[] = ['nature', 'elevation', 'shaded', 'fastest']

const show = (visible: boolean) => (visible ? 'visible' : 'none') as 'visible' | 'none'

type Props = {
  result: RouteResult | null
  start: LngLat
  end: LngLat
  visibility: Visibility
  is3D: boolean
  onMapClick: (point: LngLat) => void
  onStartChange: (point: LngLat) => void
  onEndChange: (point: LngLat) => void
}

export default function MapView({ result, start, end, visibility, is3D, onMapClick, onStartChange, onEndChange }: Props) {
  const mapRef = useRef<MapRef>(null)

  useEffect(() => {
    if (!result) return
    const [w, s, e, n] = result.bounds
    mapRef.current?.fitBounds([[w, s], [e, n]], { padding: 80, duration: 800, pitch: is3D ? PITCH_3D : 0 })
  }, [result])

  useEffect(() => {
    mapRef.current?.easeTo({ pitch: is3D ? PITCH_3D : 0, duration: 600 })
  }, [is3D])

  const handleClick = (e: MapLayerMouseEvent) => onMapClick({ lon: e.lngLat.lng, lat: e.lngLat.lat })

  return (
    <Map
      ref={mapRef}
      initialViewState={{ longitude: -79.383, latitude: 43.647, zoom: 14.5 }}
      mapStyle={BASEMAP_STYLE}
      style={{ width: '100%', height: '100%' }}
      onClick={handleClick}
      cursor="crosshair"
    >
      <NavigationControl position="top-right" visualizePitch />

      {result && (
        <>
          <Source id="streets" type="geojson" data={result.streets}>
            <Layer id="streets" type="line" layout={{ visibility: show(visibility.streets) }}
                   paint={{ 'line-color': '#9c9c9c', 'line-opacity': 0.6, 'line-width': 1 }} />
          </Source>
          <Source id="shadows" type="geojson" data={result.shadows}>
            <Layer id="shadows" type="fill" layout={{ visibility: show(visibility.shadows) }}
                   paint={{ 'fill-color': 'rgb(14, 50, 107)', 'fill-opacity': 0.35 }} />
          </Source>
          <Source id="trees" type="geojson" data={result.trees}>
            <Layer id="trees" type="fill" layout={{ visibility: show(visibility.trees) }}
                   paint={{ 'fill-color': '#3f8f3f', 'fill-opacity': 0.45 }} />
          </Source>
          <Source id="buildings" type="geojson" data={result.buildings}>
            <Layer id="buildings-2d" type="fill" layout={{ visibility: show(visibility.buildings && !is3D) }}
                   paint={{ 'fill-color': '#c7c7c7', 'fill-opacity': 0.9 }} />
            <Layer id="buildings-3d" type="fill-extrusion" layout={{ visibility: show(visibility.buildings && is3D) }}
                   paint={{ 'fill-extrusion-color': '#d4d4d4', 'fill-extrusion-height': ['get', 'height'], 'fill-extrusion-opacity': 0.85 }} />
          </Source>
          <Source id="routes" type="geojson" data={result.routes}>
            {ROUTE_ORDER.map((key) => (
              <Layer key={key} id={`route-${key}`} type="line" filter={['==', ['get', 'key'], key]}
                     layout={{ visibility: show(visibility[key]), 'line-cap': 'round', 'line-join': 'round' }}
                     paint={{ 'line-color': ['get', 'color'], 'line-width': ['get', 'width'], 'line-opacity': 0.9 }} />
            ))}
          </Source>
        </>
      )}

      <Marker longitude={start.lon} latitude={start.lat} color="#44ce1b" draggable
              onDragEnd={(e) => onStartChange({ lon: e.lngLat.lng, lat: e.lngLat.lat })} />
      <Marker longitude={end.lon} latitude={end.lat} color="#e51f1f" draggable
              onDragEnd={(e) => onEndChange({ lon: e.lngLat.lng, lat: e.lngLat.lat })} />
    </Map>
  )
}
