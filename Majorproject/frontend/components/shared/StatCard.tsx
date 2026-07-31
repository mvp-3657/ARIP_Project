'use client'
import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown, Minus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { cn } from '@/lib/utils'

interface StatCardProps {
  label: string
  value: number | string
  icon: React.ReactNode
  trend?: number
  suffix?: string
  color?: 'blue' | 'violet' | 'emerald' | 'amber'
  delay?: number
}

const COLOR_MAP = {
  blue:    { bg: 'rgba(59,130,246,0.12)',  border: 'rgba(59,130,246,0.25)',  icon: 'rgba(59,130,246,0.2)',  text: '#60a5fa' },
  violet:  { bg: 'rgba(139,92,246,0.12)', border: 'rgba(139,92,246,0.25)', icon: 'rgba(139,92,246,0.2)', text: '#a78bfa' },
  emerald: { bg: 'rgba(16,185,129,0.12)', border: 'rgba(16,185,129,0.25)', icon: 'rgba(16,185,129,0.2)', text: '#34d399' },
  amber:   { bg: 'rgba(245,158,11,0.12)', border: 'rgba(245,158,11,0.25)', icon: 'rgba(245,158,11,0.2)', text: '#fbbf24' },
}

function useCounter(target: number, duration = 1200) {
  const [val, setVal] = useState(0)
  useEffect(() => {
    let start = 0
    const step = target / (duration / 16)
    const timer = setInterval(() => {
      start += step
      if (start >= target) { setVal(target); clearInterval(timer) }
      else setVal(Math.floor(start))
    }, 16)
    return () => clearInterval(timer)
  }, [target, duration])
  return val
}

export function StatCard({ label, value, icon, trend, suffix = '', color = 'blue', delay = 0 }: StatCardProps) {
  const numVal = typeof value === 'number' ? value : 0
  const animated = useCounter(numVal)
  const c = COLOR_MAP[color]

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.4 }}
      whileHover={{ y: -3, boxShadow: `0 12px 40px ${c.border}` }}
      className="rounded-xl p-5 cursor-default transition-all duration-300"
      style={{ background: c.bg, border: `1px solid ${c.border}` }}
    >
      <div className="flex items-start justify-between mb-3">
        <div className="w-10 h-10 rounded-lg flex items-center justify-center" style={{ background: c.icon }}>
          <span style={{ color: c.text }}>{icon}</span>
        </div>
        {trend !== undefined && (
          <div className={cn('flex items-center gap-1 text-xs font-medium px-2 py-1 rounded-full',
            trend > 0  ? 'bg-emerald-500/15 text-emerald-400' :
            trend < 0  ? 'bg-red-500/15 text-red-400' :
                         'bg-white/5 text-[#64748b]'
          )}>
            {trend > 0  ? <TrendingUp className="w-3 h-3" /> :
             trend < 0  ? <TrendingDown className="w-3 h-3" /> :
                          <Minus className="w-3 h-3" />}
            {Math.abs(trend)}%
          </div>
        )}
      </div>
      <p className="text-2xl font-bold text-[#f1f5f9] font-mono">
        {typeof value === 'number' ? animated.toLocaleString() : value}{suffix}
      </p>
      <p className="text-xs text-[#64748b] mt-1 font-medium">{label}</p>
    </motion.div>
  )
}
