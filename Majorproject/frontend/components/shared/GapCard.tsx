'use client'
import { motion } from 'framer-motion'
import { Zap, ArrowRight, TrendingUp } from 'lucide-react'
import { scoreColor } from '@/lib/utils'

interface GapCardProps {
  gap: {
    id: string
    domain: string
    gap_title: string
    gap_description: string
    confidence_score: number
    innovation_potential?: number
    supporting_evidence?: unknown[]
    status?: string
  }
  index?: number
  onGenerateHypothesis?: (gap: GapCardProps['gap']) => void
}

export function GapCard({ gap, index = 0, onGenerateHypothesis }: GapCardProps) {
  const confPct = Math.round(gap.confidence_score * 100)
  const innoPct = Math.round((gap.innovation_potential ?? 0) * 100)
  const color   = scoreColor(gap.confidence_score)

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.07, duration: 0.4 }}
      whileHover={{ y: -3 }}
      className="rounded-xl p-5 border border-[#1e2d4a] bg-[#0f1629] hover:border-blue-500/30 transition-all duration-300 flex flex-col gap-3"
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap mb-1.5">
            <span className="badge badge-blue">{gap.domain}</span>
            <span className={`badge ${gap.status === 'detected' ? 'badge-amber' : 'badge-green'}`}>
              {gap.status ?? 'detected'}
            </span>
          </div>
          <h3 className="text-sm font-semibold text-[#f1f5f9] font-mono">{gap.gap_title}</h3>
        </div>
        <div
          className="w-12 h-12 rounded-full flex items-center justify-center flex-shrink-0 border-2 text-xs font-bold font-mono"
          style={{ borderColor: color, color, background: `${color}15` }}
        >
          {confPct}
        </div>
      </div>

      {/* Description */}
      <p className="text-xs text-[#94a3b8] leading-relaxed line-clamp-3">{gap.gap_description}</p>

      {/* Confidence Bar */}
      <div>
        <div className="flex justify-between text-[10px] text-[#64748b] mb-1">
          <span>Confidence Score</span><span style={{ color }}>{confPct}%</span>
        </div>
        <div className="progress-bar-track">
          <motion.div
            initial={{ width: 0 }}
            animate={{ width: `${confPct}%` }}
            transition={{ delay: index * 0.07 + 0.3, duration: 0.7, ease: 'easeOut' }}
            className="progress-bar-fill"
            style={{ background: `linear-gradient(90deg, ${color}aa, ${color})` }}
          />
        </div>
      </div>

      {/* Innovation Potential */}
      {gap.innovation_potential !== undefined && (
        <div className="flex items-center gap-2">
          <TrendingUp className="w-3.5 h-3.5 text-violet-400" />
          <span className="text-xs text-[#64748b]">Innovation Potential</span>
          <span className="text-xs font-semibold text-violet-400 ml-auto">{innoPct}%</span>
        </div>
      )}

      {/* Evidence count */}
      {gap.supporting_evidence && gap.supporting_evidence.length > 0 && (
        <p className="text-[10px] text-[#64748b]">
          {gap.supporting_evidence.length} supporting evidence item(s)
        </p>
      )}

      {/* Actions */}
      {onGenerateHypothesis && (
        <button
          onClick={() => onGenerateHypothesis(gap)}
          className="mt-auto flex items-center gap-2 text-xs font-medium text-blue-400 hover:text-blue-300 transition-colors group"
        >
          <Zap className="w-3.5 h-3.5" />
          Generate Hypothesis
          <ArrowRight className="w-3 h-3 ml-auto group-hover:translate-x-1 transition-transform" />
        </button>
      )}
    </motion.div>
  )
}
