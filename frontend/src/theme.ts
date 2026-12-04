import type { RouteKey } from './types'

export const PALETTE = {
  ink: '#191E21',
  rust: '#148DBC',
  orange: '#2D9CED',
  amber: '#427AE8',
  sand: '#91C0ED',
  sand_tint: '#EAF2FB',
} as const

// export const PALETTE = {
//   ink: '#211C19',
//   rust: '#B03C0F',
//   orange: '#E87C2C',
//   amber: '#E6A838',
//   sand: '#EDBE91',
//   sand_tint: '#FBF3EA',
// } as const

export const ROUTE_COLOURS: Record<RouteKey, string> = {
  nature: '#6E7F2B',
  elevation: '#8A3A63',
  shaded: '#3D7F7A',
  fastest: PALETTE.orange,
}

export const START_COLOUR = '#4A9BE0'
export const END_COLOUR = '#1E3A8A'
