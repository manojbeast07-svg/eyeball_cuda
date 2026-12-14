import type { LucideIcon } from 'lucide-react'
import { BrainCircuit, ClipboardCheck, Crop, Gauge, ImageUp, ScanEye, ShieldCheck } from 'lucide-react'

export type StageId =
  | 'image'
  | 'validation'
  | 'preprocessing'
  | 'classification'
  | 'gradcam'
  | 'performance'
  | 'results'

export type StageStatus = 'waiting' | 'in_progress' | 'completed' | 'failed'

export interface StageDefinition {
  id: StageId
  title: string
  short: string
  description: string
  icon: LucideIcon
  anchor: string
}

export const STAGES: StageDefinition[] = [
  {
    id: 'image',
    title: 'Eye image',
    short: 'Image',
    description: 'An image of the back of the eye is chosen from your device or from our samples.',
    icon: ImageUp,
    anchor: 'upload',
  },
  {
    id: 'validation',
    title: 'Image check',
    short: 'Check',
    description: 'The server checks that the file is a real, readable image of a suitable size.',
    icon: ShieldCheck,
    anchor: 'upload',
  },
  {
    id: 'preprocessing',
    title: 'Image preparation',
    short: 'Prepare',
    description: 'The eye area is cut out and resized for the AI.',
    icon: Crop,
    anchor: 'preprocessing',
  },
  {
    id: 'classification',
    title: 'AI grading',
    short: 'Grade',
    description: 'The AI grades the eye from 0 (healthy) to 4 (most severe).',
    icon: BrainCircuit,
    anchor: 'prediction',
  },
  {
    id: 'gradcam',
    title: 'Explanation',
    short: 'Explain',
    description: 'A heatmap shows which parts of the image mattered most.',
    icon: ScanEye,
    anchor: 'explanation',
  },
  {
    id: 'performance',
    title: 'CPU vs GPU',
    short: 'Speed',
    description: 'The same image is timed on the CPU and on the graphics card.',
    icon: Gauge,
    anchor: 'performance',
  },
  {
    id: 'results',
    title: 'Results',
    short: 'Results',
    description: 'The answer, the heatmap and the timing in one summary.',
    icon: ClipboardCheck,
    anchor: 'results',
  },
]

export const STATUS_LABEL: Record<StageStatus, string> = {
  waiting: 'Waiting',
  in_progress: 'In progress',
  completed: 'Completed',
  failed: 'Failed',
}
