import { Compass, LayoutDashboard } from 'lucide-react'
import { ButtonLink } from '../components/ui/Button'
import { EmptyState } from '../components/ui/States'

export function NotFoundPage() {
  return (
    <EmptyState
      icon={Compass}
      title="This page does not exist"
      description="The address may be mistyped, or the page has moved."
      action={
        <ButtonLink to="/" icon={LayoutDashboard}>
          Back to the overview
        </ButtonLink>
      }
      className="mt-10"
    />
  )
}
