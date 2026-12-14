import { BookOpen, LayoutDashboard, ScanEye, Zap, type LucideIcon } from 'lucide-react'

export interface NavItem {
  to: string
  label: string
  icon: LucideIcon
  description: string
}

export const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, description: 'What RetinaVisionAI does' },
  { to: '/analyze', label: 'Analyze Image', icon: ScanEye, description: 'Upload → predict → explain' },
  { to: '/gpu-lab', label: 'CPU vs GPU', icon: Zap, description: 'Speed test: CPU, basic GPU, enhanced GPU' },
  { to: '/about', label: 'About the Project', icon: BookOpen, description: 'Architecture & data' },
]
