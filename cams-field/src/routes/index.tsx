import { createFileRoute } from "@tanstack/react-router";
import { Dock, Story } from "@/components/cams/dock";
import { Field } from "@/components/cams/field";
import { Sigil } from "@/components/cams/sigil";

export const Route = createFileRoute("/")({ component: Home });

function Home() {
  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-bg text-fg">
      <header className="flex h-16 shrink-0 items-center gap-3 border-b border-line bg-nav px-4">
        <Sigil />
        <div className="min-w-0">
          <p className="font-mono text-xs tracking-widest text-conduit uppercase">Neural Nations</p>
          <h1 className="truncate font-sans text-lg leading-none text-fg">CAMS Field</h1>
        </div>
        <p className="ml-auto hidden max-w-xs text-right font-sans text-sm text-fg/80 italic sm:block">
          A thermometer, not an oracle.
        </p>
      </header>
      <div className="flex min-h-0 flex-1 flex-col xl:flex-row">
        <section className="relative min-h-0 flex-[1.35]" aria-label="CAMS force-directed field">
          <Field />
          <Story className="pointer-events-none absolute right-4 bottom-4 left-4 hidden max-w-xl xl:block" />
        </section>
        <Dock />
      </div>
    </div>
  );
}
