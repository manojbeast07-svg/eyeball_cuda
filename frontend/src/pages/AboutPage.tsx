import { AnimatePresence, motion } from 'framer-motion'
import {
  ArrowDown,
  ArrowRight,
  BookOpen,
  Check,
  Copy,
  BrainCircuit,
  Database,
  ExternalLink,
  FileCode,
  Globe,
  HardDrive,
  Microchip,
  ScanEye,
  Server,
  TriangleAlert,
  Zap,
  type LucideIcon,
} from 'lucide-react'
import { Fragment, useState, type ReactNode } from 'react'
import { FlowDots } from '../components/motion/Bits'
import { useTypewriter } from '../components/motion/Lens'
import { Reveal, Stagger, StaggerItem } from '../components/motion/Reveal'
import { Tilt } from '../components/motion/Tilt'
import { PageHeader, SectionHeading } from '../components/layout/PageHeader'
import { Card } from '../components/ui/Card'
import { Disclaimer } from '../components/ui/Disclaimer'
import { useSystemStatus } from '../hooks/useSystemStatus'
import { Technical, useDetails } from '../hooks/useDetails'
import { TechnicalHint } from '../components/ui/DetailsSwitch'
import { formatNumber } from '../lib/format'

function Node({ icon: Icon, title, items, accent }: { icon: LucideIcon; title: string; items: string[]; accent?: boolean }) {
  return (
    <div
      className={`group rounded-2xl border p-4 transition-[transform,box-shadow,border-color] duration-300 hover:-translate-y-1 hover:shadow-[var(--shadow-float)] motion-reduce:hover:translate-y-0 ${
        accent ? 'border-brand/30 bg-lavender/60 hover:border-brand/60' : 'border-line bg-white hover:border-brand/40'
      }`}
    >
      <div className="flex items-center gap-2">
        <span
          className={`grid size-8 place-items-center rounded-lg transition-transform duration-300 group-hover:-rotate-12 group-hover:scale-110 motion-reduce:transform-none ${
            accent ? 'bg-brand text-white' : 'bg-lavender text-brand'
          }`}
        >
          <Icon className="size-4" aria-hidden />
        </span>
        <span className="text-sm font-bold text-ink">{title}</span>
      </div>
      <ul className="mt-2.5 space-y-1 text-xs leading-5 text-muted">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
    </div>
  )
}

/** An arrow between two parts of the system, with data dots flowing along it (illustration). */
function Connector({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center gap-1.5 py-1 text-[11px] font-semibold text-brand lg:flex-col lg:px-1 lg:py-0" aria-hidden>
      <span className="relative h-6 w-[3px] overflow-hidden rounded-full bg-line lg:hidden">
        <FlowDots vertical count={2} duration={1.4} />
      </span>
      <ArrowDown className="size-4 lg:hidden" />
      <span className="relative hidden h-[3px] w-12 overflow-hidden rounded-full bg-line lg:block">
        <FlowDots count={2} duration={1.4} />
      </span>
      <ArrowRight className="hidden size-4 lg:block" />
      <span className="lg:max-w-[64px] lg:text-center">{label}</span>
    </div>
  )
}

/** The commands, typed out once on screen; each command has a copy button. Screen readers get the text directly. */
function Terminal({ commands }: { commands: string[][] }) {
  const lines = commands.flatMap(([label, cmd]) => [`# ${label}`, `$ ${cmd}`])
  const total = lines.reduce((n, l) => n + l.length, 0)
  const [ref, chars] = useTypewriter(total, 6)
  const [copied, setCopied] = useState<string | null>(null)
  const copy = (cmd: string) => {
    void navigator.clipboard?.writeText(cmd).then(() => {
      setCopied(cmd)
      window.setTimeout(() => setCopied((c) => (c === cmd ? null : c)), 1600)
    })
  }
  let left = chars
  const take = (text: string) => {
    const shown = Math.max(0, Math.min(text.length, left))
    left -= text.length
    return { text: text.slice(0, shown), typing: shown > 0 && shown < text.length, done: shown === text.length }
  }
  const caret = <span className="ml-0.5 inline-block h-3.5 w-1.5 translate-y-0.5 bg-brand-bright animate-pulse-soft motion-reduce:animate-none" />
  return (
    <div ref={ref} className="overflow-hidden rounded-2xl border border-[#2d2346] bg-[#1f1635] p-4 font-mono text-[12.5px] leading-7 text-[#ede9fe]">
      <div className="sr-only">
        {commands.map(([label, cmd]) => (
          <p key={label}>
            {label}: {cmd}
          </p>
        ))}
      </div>
      {commands.map(([label, cmd]) => {
        const a = take(`# ${label}`)
        const b = take(`$ ${cmd}`)
        return (
          <Fragment key={label}>
            <div className="min-h-7 text-[#a78bfa]" aria-hidden>
              {a.text}
              {a.typing && caret}
            </div>
            <div className="group flex min-h-7 items-center gap-2">
              <div className="min-w-0 flex-1 overflow-x-auto whitespace-nowrap" aria-hidden>
                {b.text}
                {(b.typing || (b.done && left === 0 && cmd === commands[commands.length - 1][1])) && caret}
              </div>
              {b.done && (
                <button
                  type="button"
                  onClick={() => copy(cmd)}
                  aria-label={`Copy command: ${cmd}`}
                  className="grid size-7 shrink-0 place-items-center rounded-lg text-[#a78bfa] opacity-60 transition hover:bg-white/10 hover:opacity-100 focus-visible:opacity-100 group-hover:opacity-100"
                >
                  <AnimatePresence mode="wait" initial={false}>
                    <motion.span
                      key={copied === cmd ? 'done' : 'copy'}
                      className="grid"
                      initial={{ scale: 0.4, opacity: 0 }}
                      animate={{ scale: 1, opacity: 1 }}
                      exit={{ scale: 0.4, opacity: 0 }}
                      transition={{ duration: 0.15 }}
                    >
                      {copied === cmd ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
                    </motion.span>
                  </AnimatePresence>
                </button>
              )}
            </div>
          </Fragment>
        )
      })}
      <span className="sr-only" aria-live="polite">
        {copied ? 'Command copied' : ''}
      </span>
    </div>
  )
}

function Architecture({ pretrained, joint }: { pretrained: boolean; joint: boolean }) {
  return (
    <figure>
      <div className="grid items-stretch gap-2 lg:grid-cols-[1fr_auto_1fr_auto_1.2fr_auto_1fr]">
        <Node icon={Globe} title="React interface" items={['Vite · TypeScript · Tailwind', 'Framer Motion · Recharts · Lucide', 'Typed API client (src/api)']} />
        <Connector label="JSON over /api" />
        <Node icon={Server} title="FastAPI service" items={['Upload validation', 'Analysis endpoints', 'Benchmark jobs & polling', 'Status & evaluation']} />
        <Connector label="one compute thread" />
        <div className="grid gap-2">
          <Node accent icon={BrainCircuit} title="PyTorch model" items={['EfficientNet-B0, 5 grades', 'FP32 / FP16 · CUDA Graphs · torch.compile', 'Grad-CAM via autograd hooks']} />
          <Node accent icon={Zap} title="Custom CUDA kernel" items={['C++/CUDA, compiled with nvcc', 'FOV crop + resize + normalize, any stride layout', 'Fed by nvJPEG GPU decoding']} />
        </div>
        <Connector label="reads & writes" />
        <Node
          icon={HardDrive}
          title="data/"
          items={[
            'IDRiD dataset (CC BY 4.0)',
            ...(joint ? ['DDR + APTOS 2019 training data (non-commercial)'] : pretrained ? ['DDR pretraining data (CC BY-NC-SA 4.0)'] : []),
            'Trained checkpoint',
            'evaluation.json',
            'benchmarks/*.json',
          ]}
        />
      </div>
      <figcaption className="mt-3 text-xs leading-5 text-muted">
        Every chart and number in the interface is produced by the right-hand side: the browser only visualizes responses. All GPU work runs on a
        single warmed-up compute thread so request latencies and benchmark runs never overlap.
      </figcaption>
    </figure>
  )
}

function Ref({ children, href }: { children: ReactNode; href: string }) {
  return (
    <StaggerItem as="li" className="text-sm leading-6">
      <a href={href} target="_blank" rel="noreferrer" className="text-ink decoration-brand/40 underline-offset-2 hover:text-brand hover:underline">
        {children}
        <ExternalLink className="ml-1 inline size-3 align-baseline text-brand" aria-hidden />
        <span className="sr-only"> (opens in a new tab)</span>
      </a>
    </StaggerItem>
  )
}

export function AboutPage() {
  const { status } = useSystemStatus()
  const { technical } = useDetails()
  const pillars: { icon: LucideIcon; title: string; text: string }[] = [
    { icon: BrainCircuit, title: 'Grade', text: 'An AI trained on public collections of eye images grades diabetic eye disease from 0 (none) to 4 (most severe).' },
    { icon: ScanEye, title: 'Explain', text: 'A heatmap, made from the AI’s own calculations, shows which parts of the image mattered most for its answer.' },
    {
      icon: Microchip,
      title: 'Speed up',
      text: 'The same AI runs on the computer’s main processor (CPU) and on a graphics card (GPU), with basic settings and with every speed-up on, timed side by side.',
    },
  ]
  // v2 models train on the whole official training set (train + val); v1 trained on the train split only.
  const splits = status?.dataset.splits
  const pooled = Boolean(status?.model.crossval)
  const trainImages = status?.model.train_images ?? (splits ? splits.train.count + (pooled ? splits.val.count : 0) : pooled ? 413 : 352)
  const camGrid = Math.round((status?.model.input_size ?? 512) / 32)
  const pretraining = status?.model.pretraining ?? null
  // v4: one training run on IDRiD + DDR + APTOS 2019 together (scripts/train_joint.py).
  const sources = status?.model.training_sources ?? null
  const joint = Boolean(sources?.length)
  const total = status?.model.train_images_total ?? 0
  const external = sources?.filter((s) => !s.name.startsWith('IDRiD')) ?? []
  const recipe = 'size=1024 aug=strong ema=0.998 epochs=60'
  const commands = [
    ['Prepare data', 'cd backend && python -m scripts.prepare_data'],
    ...(joint
      ? [
          ['Prepare DDR (download first, see README)', 'python -m scripts.prepare_ddr'],
          ['Prepare APTOS 2019 (Kaggle, after accepting its rules)', 'python -m scripts.prepare_aptos'],
          ['Pretrain on DDR + APTOS at 512 px', 'python -m scripts.pretrain_ddr --size 512 --epochs 15 --aptos'],
          ['Train on all of them at 1024 px', 'python -m scripts.train_joint --out ../data/checkpoints/retinavision_effnet_b0.pt'],
        ]
      : pretraining
      ? [
          ['Prepare DDR (download first, see README)', 'python -m scripts.prepare_ddr'],
          ['Pretrain on DDR', 'python -m scripts.pretrain_ddr --size 512 --epochs 15'],
          ['Choose a recipe', `python -m scripts.crossval --name ddr-s1024-ema ${recipe} init=../data/checkpoints/ddr_pretrain_efficientnet_b0_512.pt`],
          ['Train', 'python -m scripts.train --recipe ddr-s1024-ema'],
        ]
      : [
          ['Choose a recipe', `python -m scripts.crossval --name s1024-ema ${recipe}`],
          ['Train', 'python -m scripts.train --recipe s1024-ema'],
        ]),
    ['Evaluate', 'python -m scripts.evaluate'],
    ['Run the API', 'uvicorn app.main:app --port 8000'],
    ['Run the UI', 'cd frontend && npm install && npm run dev'],
  ]
  return (
    <div>
      <PageHeader
        eyebrow="About the project"
        title="RetinaVisionAI"
        description="A teaching project about an AI that grades diabetic eye disease, explains its answers, and shows how much a graphics card speeds it up. Every number on screen is measured for real."
      />
      <div className="space-y-16">
        <section aria-label="What the project does">
          <Stagger className="grid gap-4 md:grid-cols-3" stagger={0.12}>
            {pillars.map((p) => (
              <StaggerItem key={p.title} className="h-full">
                <Tilt max={7} className="h-full rounded-[18px]">
                  <Card className="group h-full p-5">
                    <span className="grid size-10 place-items-center rounded-xl bg-lavender text-brand transition-[transform,background-color,color] duration-300 group-hover:-rotate-12 group-hover:scale-110 group-hover:bg-brand group-hover:text-white motion-reduce:transform-none">
                      <p.icon className="size-5" aria-hidden />
                    </span>
                    <h2 className="mt-3 text-base font-bold text-ink">{p.title}</h2>
                    <p className="mt-1 text-sm leading-6 text-muted">{p.text}</p>
                  </Card>
                </Tilt>
              </StaggerItem>
            ))}
          </Stagger>
        </section>

        <Technical>
        <section aria-labelledby="architecture">
          <SectionHeading id="architecture" step="Architecture" title="How a request flows through the system" />
          <Reveal>
            <Card className="dotted-bg p-4 sm:p-6">
              <Architecture pretrained={Boolean(pretraining)} joint={joint} />
            </Card>
          </Reveal>
        </section>
        </Technical>

        <section aria-labelledby="data-license" className="grid gap-4 lg:grid-cols-2">
          <div className="min-w-0">
            <SectionHeading id="data-license" step="Data" title="Dataset and attribution" />
            <Card className="p-5">
              <div className="flex items-center gap-2 text-sm font-bold text-ink">
                <Database className="size-4 text-brand" aria-hidden /> Indian Diabetic Retinopathy Image Dataset (IDRiD) — disease grading
              </div>
              <p className="mt-2 text-sm leading-6 text-muted">
                {technical
                  ? '516 colour fundus images (4288 × 2848 px) graded on the international DR scale by medical experts. Released under '
                  : '516 images of the back of the eye, each graded by eye specialists. Free to use with credit under '}
                <a className="font-semibold text-brand hover:underline" href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">
                  CC BY 4.0
                </a>
                {technical ? '. The bundled samples are held-out test images, downscaled to 1600 px.' : '. Our sample images come from its test set.'}
              </p>
              <p className="mt-3 rounded-xl bg-canvas px-3 py-2.5 text-xs leading-5 text-ink">
                Porwal P., Pachade S., Kamble R., Kokare M., Deshmukh G., Sahasrabuddhe V., Meriaudeau F. Indian Diabetic Retinopathy Image Dataset
                (IDRiD). IEEE Dataport, 2018. doi:10.21227/H25W98
              </p>
              {technical && status?.dataset.splits && (
                <p className="mt-3 text-xs text-muted">
                  Prepared on this server:{' '}
                  {joint
                    ? `${status.dataset.splits.train.count + status.dataset.splits.val.count} training images (${trainImages} trained on, together with ${formatNumber(total - trainImages)} DDR and APTOS images) · `
                    : status.model.crossval
                    ? `${status.dataset.splits.train.count + status.dataset.splits.val.count} training images (5-fold cross-validation; ${trainImages} used to train the final model) · `
                    : `${status.dataset.splits.train.count} training · ${status.dataset.splits.val.count} validation · `}
                  {status.dataset.splits.test.count} test images.
                </p>
              )}
            </Card>
            {joint && (
              <Card className="mt-4 p-5">
                <div className="flex items-center gap-2 text-sm font-bold text-ink">
                  <Database className="size-4 text-brand" aria-hidden /> More training data: DDR and APTOS 2019
                </div>
                <p className="mt-2 text-sm leading-6 text-muted">
                  {technical
                    ? `The network was trained in one run at 1024 px on ${formatNumber(total)} graded fundus images: ${sources!
                        .map((s) => `${formatNumber(s.images)} from ${s.name.split(' — ')[0]}`)
                        .join(', ')}. It started from a 512 px pretraining on the DDR and APTOS images. DDR comes from clinical sites in China; APTOS 2019 from Aravind Eye Hospital, India.`
                    : `The AI learned from ${formatNumber(total)} graded eye images from clinics in India and China, including the ${trainImages} IDRiD training images.`}{' '}
                  DDR is released under{' '}
                  <a className="font-semibold text-brand hover:underline" href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">
                    CC BY-NC-SA 4.0
                  </a>{' '}
                  and APTOS 2019 under its Kaggle competition rules (non-commercial research and education, no redistribution), so the trained
                  model is for non-commercial use only. None of their images is shown in this app.
                </p>
                <p className="mt-3 rounded-xl bg-canvas px-3 py-2.5 text-xs leading-5 text-ink">
                  Li T. et al. Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening. Information Sciences 501 (2019).
                  · Asia Pacific Tele-Ophthalmology Society. APTOS 2019 Blindness Detection. Kaggle, 2019.
                </p>
              </Card>
            )}
            {pretraining && !joint && (
              <Card className="mt-4 p-5">
                <div className="flex items-center gap-2 text-sm font-bold text-ink">
                  <Database className="size-4 text-brand" aria-hidden /> {pretraining.dataset ?? 'Pretraining data'} (pretraining)
                </div>
                <p className="mt-2 text-sm leading-6 text-muted">
                  {technical
                    ? `Before fine-tuning on IDRiD, the network was trained on ${formatNumber(pretraining.images ?? 0)} graded fundus images from clinical sites in China. Released under `
                    : `The AI first practised on ${formatNumber(pretraining.images ?? 0)} graded eye images from clinics in China. Released under `}
                  <a className="font-semibold text-brand hover:underline" href="https://creativecommons.org/licenses/by-nc-sa/4.0/" target="_blank" rel="noreferrer">
                    CC BY-NC-SA 4.0
                  </a>
                  , so the trained model is for non-commercial use only, and models derived from it must be shared under the same licence.
                </p>
                {pretraining.citation && <p className="mt-3 rounded-xl bg-canvas px-3 py-2.5 text-xs leading-5 text-ink">{pretraining.citation}</p>}
              </Card>
            )}
          </div>
          <div className="min-w-0">
            <SectionHeading id="limitations" step="Honest limitations" title="What this prototype cannot do" />
            <Card className="p-5">
              <Stagger as="ul" className="space-y-2.5 text-sm leading-6 text-muted" stagger={0.08}>
                {(technical ? [
                  joint
                    ? `Only ${trainImages} of its ${formatNumber(total)} training images come from IDRiD, the camera and population of the test images; the rest are from ${external.map((s) => s.name.split(' — ')[0].replace(' Blindness Detection', '')).join(' and ')}. Performance on other populations and cameras is unknown.`
                    : pretraining
                    ? `Fine-tuned on only ${trainImages} IDRiD images (one population, one camera type) after pretraining on ${formatNumber(pretraining.images ?? 0)} DDR images from China; performance on other populations and cameras is unknown.`
                    : `Trained on only ${trainImages} images from one dataset, one population and one camera type; performance on other images is unknown.`,
                  'No external or prospective validation; the test split is small (103 images, 5 of them mild NPDR), so metrics have wide uncertainty.',
                  `Grad-CAM shows what influenced the score, not where lesions are; its ${camGrid} × ${camGrid} grid is coarse.`,
                  'Benchmarks describe this server only (its CPU threads, GPU and drivers). Other hardware will give different numbers.',
                  'The fundus check at upload is a heuristic warning, not a guarantee that the image is a retinal image.',
                ] : [
                  joint
                    ? `It learned from ${formatNumber(total)} eye images from India and China. It may do worse on images of other people or from other cameras.`
                    : pretraining
                    ? `It learned from ${formatNumber(pretraining.images ?? 0)} eye images from China and then ${trainImages} from India. It may do worse on images of other people or from other cameras.`
                    : `It learned from only ${trainImages} eye images from one population. It may do worse on images of other people or from other cameras.`,
                  'It has never been tested in a real clinic, so it must not be used for real patients.',
                  'The heatmap shows where the AI looked, not where the disease is.',
                  'The speed results describe this computer only. Other computers will give different numbers.',
                  'The check at upload only warns when an image does not look like an eye image. It can be fooled.',
                ]).map((item) => (
                  <StaggerItem key={item} as="li" className="flex gap-2">
                    <TriangleAlert className="mt-1 size-4 shrink-0 text-warning" aria-hidden />
                    <span>{item}</span>
                  </StaggerItem>
                ))}
              </Stagger>
              <Disclaimer className="mt-4" />
            </Card>
          </div>
        </section>

        <Technical>
        <section aria-labelledby="run" className="grid gap-4 lg:grid-cols-2">
          <div className="min-w-0">
            <SectionHeading id="run" step="Reproduce it" title="Run the project" />
            <Terminal commands={commands} />
            <p className="mt-2 flex items-center gap-1.5 text-xs text-muted">
              <FileCode className="size-3.5" aria-hidden /> Full instructions are in README.md at the repository root.
            </p>
          </div>
          <div className="min-w-0">
            <SectionHeading id="references" step="References" title="Further reading" />
            <Card className="p-5">
              <Stagger as="ul" className="space-y-1.5" stagger={0.07}>
                <Ref href="https://arxiv.org/abs/1610.02391">Selvaraju et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization.</Ref>
                <Ref href="https://arxiv.org/abs/1905.11946">Tan &amp; Le (2019). EfficientNet: Rethinking model scaling for convolutional neural networks.</Ref>
                <Ref href="https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid">Porwal et al. (2018). IDRiD dataset, IEEE DataPort.</Ref>
                <Ref href="https://github.com/nkicsl/DDR-dataset">Li et al. (2019). DDR dataset: diagnostic assessment of deep learning algorithms for DR screening.</Ref>
                <Ref href="https://pytorch.org/tutorials/advanced/cpp_extension.html">PyTorch tutorial: custom C++ and CUDA extensions.</Ref>
                <Ref href="https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs">PyTorch documentation: CUDA Graphs.</Ref>
              </Stagger>
              <p className="mt-3 flex items-center gap-1.5 text-xs text-muted">
                <BookOpen className="size-3.5" aria-hidden /> External links open in a new tab.
              </p>
            </Card>
          </div>
        </section>
        </Technical>
        <TechnicalHint>The technical view adds the system architecture, the commands to rebuild everything and further reading.</TechnicalHint>
      </div>
    </div>
  )
}
