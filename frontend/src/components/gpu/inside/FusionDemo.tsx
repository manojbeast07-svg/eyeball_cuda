import { LayoutGroup, motion, useReducedMotion } from 'framer-motion'
import { ArrowDownUp, Combine, Split } from 'lucide-react'
import { useState } from 'react'
import { Button } from '../../ui/Button'
import { cn } from '../../ui/cn'

// One block of the network, simplified: the steps the GPU runs in order, and how torch.compile groups them.
const STEPS = ['Conv', 'Norm', 'Sigmoid', 'Multiply', 'Conv', 'Norm', 'Add']
const MERGED = [[0], [1, 2, 3], [4], [5, 6]]

/** Illustration: separate steps (one memory trip each) merge into fewer, bigger steps. */
export function FusionDemo({ real }: { real: { eager: number; compiled: number } | null }) {
  const reduce = useReducedMotion()
  const [merged, setMerged] = useState(false)
  const groups = merged ? MERGED : STEPS.map((_, i) => [i])
  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted">
          Trips to memory:{' '}
          <motion.strong key={groups.length} initial={reduce ? false : { scale: 1.4 }} animate={{ scale: 1 }} className="tabular inline-block text-base font-extrabold text-ink">
            {groups.length}
          </motion.strong>
        </p>
        <Button size="sm" variant="soft" icon={merged ? Split : Combine} onClick={() => setMerged((m) => !m)}>
          {merged ? 'Show separate steps' : 'Merge steps'}
        </Button>
      </div>
      <LayoutGroup>
        <ul className="mt-3 flex flex-wrap gap-1.5" aria-label={merged ? 'Merged steps' : 'Separate steps'}>
          {groups.map((g) => (
            <motion.li
              key={g.join('-')}
              layout={!reduce}
              transition={{ type: 'spring', stiffness: 380, damping: 30 }}
              className={cn('flex flex-col items-center rounded-lg border px-2 py-1.5', g.length > 1 ? 'border-brand bg-lavender' : 'border-line bg-white')}
            >
              <span className="text-[11px] font-semibold text-ink">{g.map((i) => STEPS[i]).join(' + ')}</span>
              <ArrowDownUp className="mt-0.5 size-3 text-muted" aria-label="one trip to memory" />
            </motion.li>
          ))}
        </ul>
      </LayoutGroup>
      <p className="mt-2.5 text-xs leading-5 text-muted" aria-live="polite">
        {merged
          ? 'Merged: the data stays on the chip between Norm, Sigmoid and Multiply instead of going back to memory each time.'
          : 'Separate: every step reads its input from memory and writes its result back.'}{' '}
        Illustration of one block{real ? `; in the whole network torch.compile cut ${real.eager} GPU programs to ${real.compiled}.` : '.'}
      </p>
    </div>
  )
}
