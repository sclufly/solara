type IconProps = { colour: string; height?: number; className?: string }

export function PinIcon({ colour, height = 41, className = 'marker-icon' }: IconProps) {
  return (
    <svg className={className} width={(27 / 41) * height} height={height} viewBox="0 0 27 41" aria-label="Start">
      <ellipse cx="13.5" cy="39" rx="5" ry="2" fill="rgba(0, 0, 0, 0.2)" />
      <path d="M13.5 1C6.6 1 1 6.6 1 13.5 1 22.8 13.5 39 13.5 39S26 22.8 26 13.5C26 6.6 20.4 1 13.5 1z"
            fill={colour} stroke="rgba(0, 0, 0, 0.25)" strokeWidth="1" />
      <circle cx="13.5" cy="13.5" r="4.5" fill="#fff" />
    </svg>
  )
}

const FLAG_COLS = 4
const FLAG_ROWS = 3
const CELL = 6

export function FinishFlagIcon({ colour, height = 41, className = 'marker-icon' }: IconProps) {
  const squares = []
  for (let r = 0; r < FLAG_ROWS; r++) {
    for (let c = 0; c < FLAG_COLS; c++) {
      if ((r + c) % 2 === 0) squares.push(<rect key={`${r}-${c}`} x={5 + c * CELL} y={2 + r * CELL} width={CELL} height={CELL} fill={colour} />)
    }
  }
  return (
    <svg className={className} width={(32 / 41) * height} height={height} viewBox="0 0 32 41" aria-label="End">
      <ellipse cx="4" cy="39" rx="4" ry="1.6" fill="rgba(0, 0, 0, 0.2)" />
      <rect x="5" y="2" width={FLAG_COLS * CELL} height={FLAG_ROWS * CELL} fill="#fff" stroke={colour} strokeWidth="1.5" />
      {squares}
      <line x1="4" y1="1" x2="4" y2="39" stroke={colour} strokeWidth="2.5" strokeLinecap="round" />
    </svg>
  )
}

export const FLAG_OFFSET: [number, number] = [12, 0]
