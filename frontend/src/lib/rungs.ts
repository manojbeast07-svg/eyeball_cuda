import { Crop, Cpu, ImageDown, Layers, Microchip, Sigma, type LucideIcon } from 'lucide-react'
import type { LadderRungId } from '../api/types'
import { TIERS } from './tiers'

/** Each rung keeps everything above it and adds one speed-up; the last one is the enhanced GPU. */
export const RUNGS: { id: LadderRungId; name: string; text: string; tagline: string; icon: LucideIcon }[] = [
  { id: 'cpu', name: 'CPU', icon: Cpu, tagline: 'everything on the main processor', text: 'The computer’s main processor does everything: opens each image, prepares it and runs the AI.' },
  { id: 'basic', name: 'Basic GPU', icon: Microchip, tagline: 'the AI runs on the graphics card', text: 'The AI moves to the graphics card, but the main processor still opens every image, one at a time.' },
  { id: 'gpu_decode', name: '+ GPU opens the images', icon: ImageDown, tagline: 'no more waiting for the main processor', text: 'The graphics card opens the images itself, 16 at once, so it no longer waits for the main processor.' },
  { id: 'kernel', name: '+ Custom GPU program', icon: Crop, tagline: 'crop and resize in one step', text: 'A hand-written graphics-card program cuts out and resizes the eye in a single step.' },
  { id: 'fp16', name: '+ 16-bit maths', icon: Sigma, tagline: 'shorter, faster numbers', text: 'Shorter numbers, which the card’s special maths cores calculate much faster.' },
  { id: 'compile', name: '+ Planned work', icon: Layers, tagline: 'merged steps, recorded once', text: 'Many small steps are merged into fewer big ones, and the whole job is recorded once and replayed.' },
]

export const rungColor = (id: LadderRungId) => (id === 'cpu' ? TIERS.cpu.color : id === 'compile' ? TIERS.enhanced.color : TIERS.basic.color)
