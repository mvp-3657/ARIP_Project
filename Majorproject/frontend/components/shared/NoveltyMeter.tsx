'use client'
import { useEffect, useRef } from 'react'
import { motion } from 'framer-motion'

interface NoveltyMeterProps {
  score: number  // 0–1
  label?: string
  size?: number
}

export function NoveltyMeter({ score, label = 'Novelty Score', size = 180 }: NoveltyMeterProps) {
  const pct     = Math.min(1, Math.max(0, score))
  const degrees = pct * 240 - 120   // arc from -120° to +120°
  const display = Math.round(pct * 100)

  // Color gradient: red → amber → emerald
  const getColor = (p: number) => {
    if (p >= 0.7) return '#10b981'
    if (p >= 0.45) return '#f59e0b'
    return '#ef4444'
  }
  const color = getColor(pct)

  const r = (size / 2) * 0.78
  const cx = size / 2
  const cy = size / 2
  const strokeWidth = size * 0.075
  const circumference = 2 * Math.PI * r
  const arcFraction = 2 / 3   // 240° out of 360°
  const dashArray  = circumference * arcFraction
  const dashOffset = dashArray * (1 - pct)

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="-rotate-[210deg]">
          {/* Track */}
          <circle
            cx={cx} cy={cy} r={r}
            fill="none"
            stroke="rgba(255,255,255,0.06)"
            strokeWidth={strokeWidth}
            strokeDasharray={`${dashArray} ${circumference}`}
            strokeLinecap="round"
          />
          {/* Animated Fill */}
          <motion.circle
            cx={cx} cy={cy} r={r}
            fill="none"
            stroke={color}
            strokeWidth={strokeWidth}
            strokeDasharray={`${dashArray} ${circumference}`}
            strokeLinecap="round"
            initial={{ strokeDashoffset: dashArray }}
            animate={{ strokeDashoffset: dashOffset }}
            transition={{ duration: 1.4, ease: 'easeOut' }}
            style={{ filter: `drop-shadow(0 0 ${size * 0.04}px ${color})` }}
          />
        </svg>
        {/* Center Value */}
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <motion.span
            initial={{ opacity: 0, scale: 0.5 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.5, duration: 0.5 }}
            className="font-bold font-mono leading-none"
            style={{ fontSize: size * 0.22, color }}
          >
            {display}
          </motion.span>
          <span className="text-[#64748b] font-mono" style={{ fontSize: size * 0.07 }}>/ 100</span>
        </div>
      </div>
      <p className="text-xs text-[#94a3b8] font-medium text-center">{label}</p>
      <div className={`badge ${pct >= 0.7 ? 'badge-green' : pct >= 0.45 ? 'badge-amber' : 'badge-red'}`}>
        {pct >= 0.7 ? 'Highly Novel' : pct >= 0.45 ? 'Moderately Novel' : 'Low Novelty'}
      </div>
    </div>
  )
}
