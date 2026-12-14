import { motion, useReducedMotion } from 'framer-motion'
import { ArrowRight, BrainCircuit, ClipboardCheck, Gauge, ImageUp, ScanEye, Sparkles, type LucideIcon } from 'lucide-react'
import { useAmbientMotion } from '../components/motion/ambient'
import { AnimatedNumber, WordReveal } from '../components/motion/Bits'
import { Magnetic } from '../components/motion/Magnetic'
import { Reveal, Stagger, StaggerItem } from '../components/motion/Reveal'
import { Tilt } from '../components/motion/Tilt'
import { Link } from 'react-router'
import { HeroIllustration } from '../components/illustrations/HeroIllustration'
import { SectionHeading } from '../components/layout/PageHeader'
import { LiveProjectStatus } from '../components/LiveProjectStatus'
import { WorkflowPipeline } from '../components/WorkflowPipeline'
import { ButtonLink } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Term } from '../components/ui/Term'
import { useAnalysis } from '../hooks/useAnalysis'
import { useSystemStatus } from '../hooks/useSystemStatus'
import { Technical } from '../hooks/useDetails'
import { TechnicalHint } from '../components/ui/DetailsSwitch'

const STEPS: { n: string; title: string; text: string; icon: LucideIcon; to: string; cta: string }[] = [
  {
    n: '01',
    title: 'Upload an eye image',
    text: 'Upload an image of the back of the eye. The server checks it first.',
    icon: ImageUp,
    to: '/analyze#upload',
    cta: 'Open the studio',
  },
  {
    n: '02',
    title: 'Let the AI grade it',
    text: 'The AI grades diabetic eye disease from 0 (healthy) to 4 (most severe) and says how sure it is.',
    icon: BrainCircuit,
    to: '/analyze#prediction',
    cta: 'See a prediction',
  },
  {
    n: '03',
    title: 'See where the AI looked',
    text: 'A heatmap shows which parts of the image mattered most for the answer.',
    icon: ScanEye,
    to: '/analyze#explanation',
    cta: 'See the heatmap',
  },
  {
    n: '04',
    title: 'Compare CPU and GPU speed',
    text: 'See how much faster a graphics card grades eye images, with basic settings and with every speed-up on.',
    icon: Gauge,
    to: '/gpu-lab',
    cta: 'Open the speed test',
  },
]

function HeroFacts() {
  const { status } = useSystemStatus()
  const enhanced = status?.speed_test?.tiers.find((t) => t.id === 'enhanced')
  const msFormat = (v: number) => `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`
  const facts = [
    {
      label: 'GPU speed-up',
      // Measured numbers count up into place.
      value: enhanced?.speedup_vs_cpu ? (
        <AnimatedNumber value={enhanced.speedup_vs_cpu} format={(v) => `${Math.round(v)}× faster`} duration={1.6} />
      ) : status ? (
        'Not measured'
      ) : (
        '…'
      ),
      hint: enhanced ? 'enhanced GPU vs CPU' : 'run the speed test',
    },
    {
      label: 'Per image',
      value: enhanced ? <AnimatedNumber value={enhanced.ms_per_image} format={msFormat} duration={1.6} /> : status ? 'Not measured' : '…',
      hint: enhanced ? 'on the enhanced GPU' : 'run the speed test',
    },
    {
      label: 'Graphics card',
      value: status ? (status.hardware.cuda.available ? 'Yes' : 'None') : '…',
      hint: status?.hardware.cuda.available ? status.hardware.cuda.name : 'CPU only',
    },
  ]
  return (
    <Stagger as="div" className="mt-9 grid max-w-xl grid-cols-3 gap-2 sm:gap-3" stagger={0.1}>
      {facts.map((f) => (
        <StaggerItem key={f.label} className="min-w-0">
          <Tilt max={8} className="rounded-2xl">
            <dl className="min-w-0 rounded-2xl border border-line bg-white/80 px-3 py-3 transition-shadow hover:shadow-[var(--shadow-card)] sm:px-3.5">
              <dt className="truncate text-[11px] font-semibold uppercase tracking-wide text-muted">{f.label}</dt>
              <dd className="tabular mt-1 text-base font-extrabold tracking-tight text-ink sm:text-lg">{f.value}</dd>
              <dd className="truncate text-[11px] text-muted" title={f.hint}>
                {f.hint}
              </dd>
            </dl>
          </Tilt>
        </StaggerItem>
      ))}
    </Stagger>
  )
}

export function OverviewPage() {
  const reduce = useReducedMotion()
  const ambient = useAmbientMotion()
  const analysis = useAnalysis()
  const hasSession = analysis.file !== null
  const summaryReady = analysis.stages.results.status === 'completed'

  return (
    <div className="space-y-20">
      {/* Hero */}
      <section className="grid items-center gap-12 lg:grid-cols-[1.15fr_0.85fr] lg:gap-10" aria-labelledby="hero-title">
        <div>
          <motion.p
            initial={{ opacity: 0, y: reduce ? 0 : 6, scale: reduce ? 1 : 0.92 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ type: 'spring', stiffness: 300, damping: 20 }}
            className="inline-flex items-center gap-2 rounded-full border border-brand/20 bg-white px-3 py-1 text-xs font-semibold text-brand-deep"
          >
            <motion.span
              className="inline-flex"
              animate={{
                transform: ambient
                  ? ['rotate(0deg) scale(1)', 'rotate(18deg) scale(1.2)', 'rotate(-10deg) scale(1.05)', 'rotate(0deg) scale(1)', 'rotate(0deg) scale(1)']
                  : 'rotate(0deg) scale(1)',
              }}
              transition={ambient ? { duration: 4, times: [0, 0.18, 0.4, 0.6, 1], repeat: Infinity } : { duration: 0.2 }}
            >
              <Sparkles className="size-3.5 text-brand" aria-hidden />
            </motion.span>{' '}
            Eye-disease AI · CPU vs GPU speed
          </motion.p>
          <h1 id="hero-title" className="mt-5 text-[38px] font-extrabold leading-[1.08] tracking-[-0.035em] text-ink sm:text-[50px]">
            <WordReveal className="block" text="See the disease." delay={0.1} />
            {/* The gradient line wipes in; pointing at it makes its colours drift (still with reduced motion). */}
            <motion.span
              className="block bg-gradient-to-r from-brand-bright via-brand to-brand-deep bg-[length:220%_100%] bg-clip-text pb-1 text-transparent"
              initial={reduce ? { opacity: 0 } : { clipPath: 'inset(0 100% 0 0)', backgroundPosition: '0% 50%' }}
              animate={reduce ? { opacity: 1 } : { clipPath: 'inset(0 0% 0 0)', backgroundPosition: '0% 50%' }}
              whileHover={reduce ? undefined : { backgroundPosition: ['0% 50%', '100% 50%', '0% 50%'] }}
              transition={{
                clipPath: { duration: 0.9, delay: 0.45, ease: [0.22, 1, 0.36, 1] },
                backgroundPosition: { duration: 2.4, repeat: Infinity, ease: 'easeInOut' },
                opacity: { duration: 0.4 },
              }}
            >
              Understand the AI.
            </motion.span>
            <WordReveal className="block" text="Measure the acceleration." delay={0.75} />
          </h1>
          <motion.p
            className="mt-5 max-w-xl text-[17px] leading-8 text-muted"
            initial={{ opacity: 0, y: reduce ? 0 : 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 1.05, duration: 0.5 }}
          >
            Upload an image of the back of the eye. The AI grades diabetic eye disease, shows where it looked, and measures how much faster a
            graphics card does the work than the computer’s main processor.
          </motion.p>
          <motion.div
            className="mt-8 flex flex-wrap gap-3"
            initial={{ opacity: 0, y: reduce ? 0 : 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 1.2, type: 'spring', stiffness: 220, damping: 22 }}
          >
            <Magnetic>
              <ButtonLink to="/analyze" size="lg" icon={ScanEye}>
                Analyze an image
              </ButtonLink>
            </Magnetic>
            <Magnetic>
              <ButtonLink to="/gpu-lab" size="lg" variant="secondary" iconRight={ArrowRight}>
                Compare CPU vs GPU
              </ButtonLink>
            </Magnetic>
            <Magnetic>
              <ButtonLink to="/analyze#results" size="lg" variant="secondary" icon={ClipboardCheck}>
                {summaryReady ? 'Go to your summary' : 'Go to summary'}
              </ButtonLink>
            </Magnetic>
          </motion.div>
          <HeroFacts />
        </div>
        <HeroIllustration />
      </section>

      {/* How it works */}
      <section aria-labelledby="how-title">
        <SectionHeading
          id="how-title"
          step="How it works"
          title="Four steps, from image to speed test"
          description="Every step is a real operation on the server. Click a step to jump straight to it."
        />
        <Stagger as="ol" className="grid gap-4 md:grid-cols-2 xl:grid-cols-4" stagger={0.1}>
          {STEPS.map((step, i) => (
            <StaggerItem key={step.n} as="li" className="relative h-full">
              <Tilt className="h-full rounded-2xl" max={7}>
              <Link
                to={step.to}
                className="group flex h-full flex-col rounded-2xl border border-line bg-white p-5 shadow-[var(--shadow-card)] transition-[border-color,box-shadow] hover:border-brand/40 hover:shadow-[var(--shadow-float)]"
              >
                <div className="flex items-center justify-between">
                  <span className="grid size-11 place-items-center rounded-2xl bg-lavender text-brand transition-[background-color,color,transform] duration-300 group-hover:-rotate-6 group-hover:scale-110 group-hover:bg-brand group-hover:text-white motion-reduce:group-hover:rotate-0 motion-reduce:group-hover:scale-100">
                    <step.icon className="size-5" aria-hidden />
                  </span>
                  <span className="font-display text-3xl font-extrabold text-[#ebe4f7] transition-colors duration-300 group-hover:text-lavender">{step.n}</span>
                </div>
                <h3 className="mt-4 text-base font-bold text-ink">{step.title}</h3>
                <p className="mt-1.5 flex-1 text-sm leading-6 text-muted">{step.text}</p>
                <span className="mt-4 inline-flex items-center gap-1 text-sm font-semibold text-brand">
                  {step.cta} <ArrowRight className="size-4 transition-transform group-hover:translate-x-1" aria-hidden />
                </span>
              </Link>
              </Tilt>
              {i < STEPS.length - 1 && (
                <motion.span
                  aria-hidden
                  className="absolute -right-3.5 top-1/2 z-20 hidden size-7 place-items-center rounded-full border border-line bg-white text-brand xl:grid"
                  animate={{ transform: ambient ? ['translate(0px, -50%)', 'translate(3px, -50%)', 'translate(0px, -50%)'] : 'translate(0px, -50%)' }}
                  transition={ambient ? { duration: 1.6, repeat: Infinity, ease: 'easeInOut', delay: i * 0.25 } : { duration: 0.2 }}
                >
                  <ArrowRight className="size-3.5" />
                </motion.span>
              )}
            </StaggerItem>
          ))}
        </Stagger>
      </section>

      <Technical>
      {/* Full pipeline */}
      <section aria-labelledby="pipeline-title">
        <SectionHeading
          id="pipeline-title"
          step="The pipeline"
          title="From retinal image to results"
          description={
            <>
              Seven stages, each backed by an API call. The statuses below are live: they follow your current analysis session and
              only turn green when the server reports success. <Term term="Grad-CAM" /> and <Term term="CUDA" /> are explained
              along the way.
            </>
          }
          actions={
            <ButtonLink to="/analyze" variant={hasSession ? 'secondary' : 'primary'} iconRight={ArrowRight}>
              {hasSession ? 'Open current analysis' : 'Start an analysis'}
            </ButtonLink>
          }
        />
        <Reveal>
        <Card className="dotted-bg p-4 sm:p-6">
          <WorkflowPipeline stages={analysis.stages} linkFor={(s) => `/analyze#${s.anchor}`} />
          {!hasSession && (
            <p className="mt-4 rounded-xl bg-white/90 px-3 py-2 text-center text-sm text-muted">
              No image in this session yet — every stage is <strong className="font-semibold text-ink">waiting</strong>. Upload an image in the
              Analyze studio to watch them progress.
            </p>
          )}
        </Card>
        </Reveal>
      </section>

      {/* Live status */}
      <section aria-labelledby="status-title">
        <SectionHeading
          id="status-title"
          step="Live project status"
          title="What is running right now"
          description="Read from the backend every few seconds. Anything that has not been measured is shown as pending — never estimated."
        />
        <LiveProjectStatus />
      </section>
      </Technical>
      <TechnicalHint>The technical view adds the live analysis pipeline and the server's live status: model, GPU, CUDA kernel, data and benchmarks.</TechnicalHint>
    </div>
  )
}
