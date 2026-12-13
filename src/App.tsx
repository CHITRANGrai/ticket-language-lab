import { useEffect, useMemo, useState, type CSSProperties } from 'react'

type Scores = { name: string; accuracy: number; precision: number; recall: number; f1: number }
type Example = { text: string; expected: string; predicted: string }
type FineTune = Scores & { train_loss: number; epochs: number; misses: Example[] }
type Scorer = {
  classes: string[]
  idf: number[]
  intercept: number[]
  coef: number[][]
  vocabulary: Record<string, number>
}
type Results = {
  train_rows: number
  test_rows: number
  labels: string[]
  train_counts: Record<string, number>
  baseline: Scores
  model: Scores
  confusion: number[][]
  top_terms: Record<string, string[]>
  misses: Example[]
  examples: Example[]
  scorer: Scorer
  cleaning: string
}

type MetricKey = 'accuracy' | 'precision' | 'recall' | 'f1'
type Series = { id: string; short: string; name: string; color: string; scores: Scores }

const METRICS: { key: MetricKey; label: string }[] = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1', label: 'F1' },
]

const pretty = (value: string) => value.replaceAll('_', ' ')

function clean(text: string) {
  return text.toLowerCase().replace(/'s/g, '').replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim()
}

function predict(text: string, scorer: Scorer) {
  const tokens = clean(text).match(/\b[a-z0-9]{2,}\b/g) ?? []
  const grams = [...tokens]
  for (let index = 0; index < tokens.length - 1; index += 1) grams.push(`${tokens[index]} ${tokens[index + 1]}`)
  const counts = new Map<number, number>()
  const known: string[] = []
  for (const gram of grams) {
    const index = scorer.vocabulary[gram]
    if (index === undefined) continue
    counts.set(index, (counts.get(index) ?? 0) + scorer.idf[index])
    known.push(gram)
  }
  let norm = 0
  for (const value of counts.values()) norm += value * value
  norm = Math.sqrt(norm)
  const totals = scorer.classes.map((_, row) => {
    let total = scorer.intercept[row]
    if (norm) {
      for (const [index, value] of counts) total += scorer.coef[row][index] * (value / norm)
    }
    return total
  })
  const peak = Math.max(...totals)
  const weights = totals.map((total) => Math.exp(total - peak))
  const sum = weights.reduce((left, right) => left + right, 0)
  const rows = scorer.classes.map((label, index) => ({ label, share: weights[index] / sum }))
  rows.sort((a, b) => b.share - a.share)
  return { rows, known: [...new Set(known)].slice(0, 8), empty: counts.size === 0 }
}

function tickLabel(tick: number) {
  if (tick === 0 || tick === 1) return String(tick)
  return tick.toFixed(2).replace(/0$/, '')
}

function heatStyle(count: number, same: boolean): CSSProperties {
  if (count === 0) return { background: '#f3f7f4', color: '#655c53' }
  const amount = 0.22 + (count / 5) * 0.78
  return {
    background: same ? `rgba(31, 107, 74, ${amount})` : `rgba(157, 28, 28, ${amount})`,
    color: count >= 3 ? '#fffdf8' : '#1c1916',
  }
}

function ScorePlot({
  series,
  only,
  onPick,
  onHover,
}: {
  series: Series[]
  only: string | null
  onPick: (id: string, detail: string) => void
  onHover: (detail: string | null) => void
}) {
  const width = 640
  const height = 250
  const pad = { l: 36, r: 8, t: 12, b: 32 }
  const innerW = width - pad.l - pad.r
  const innerH = height - pad.t - pad.b
  const groupW = innerW / METRICS.length
  const gap = 5
  const barW = Math.min(22, (groupW * 0.74 - gap * (series.length - 1)) / series.length)
  const groupInner = series.length * barW + (series.length - 1) * gap
  const yOf = (value: number) => pad.t + innerH - value * innerH

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="plot" role="img" aria-label="Accuracy, precision, recall, and F1 for each model">
      {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
        <g key={tick}>
          <line className="grid" x1={pad.l} x2={width - pad.r} y1={yOf(tick)} y2={yOf(tick)} />
          <text x={pad.l - 6} y={yOf(tick) + 3} textAnchor="end">{tickLabel(tick)}</text>
        </g>
      ))}
      {METRICS.map((metric, metricIndex) => {
        const groupX = pad.l + metricIndex * groupW + (groupW - groupInner) / 2
        return (
          <g key={metric.key}>
            {series.map((serie, seriesIndex) => {
              const value = serie.scores[metric.key]
              const barH = value * innerH
              const x = groupX + seriesIndex * (barW + gap)
              const faded = Boolean(only && only !== serie.id)
              const detail = `${serie.short} ${metric.label.toLowerCase()} ${value.toFixed(3)}`
              return (
                <g key={serie.id}>
                  <rect
                    className="hit"
                    x={x - 2}
                    y={pad.t}
                    width={barW + 4}
                    height={innerH}
                    fill="transparent"
                    tabIndex={0}
                    role="button"
                    aria-label={detail}
                    onMouseEnter={() => onHover(detail)}
                    onMouseLeave={() => onHover(null)}
                    onFocus={() => onHover(detail)}
                    onBlur={() => onHover(null)}
                    onClick={() => onPick(serie.id, detail)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault()
                        onPick(serie.id, detail)
                      }
                    }}
                  />
                  <rect
                    x={x}
                    y={yOf(value)}
                    width={barW}
                    height={Math.max(barH, 0)}
                    rx={3}
                    fill={serie.color}
                    opacity={faded ? 0.28 : 1}
                    pointerEvents="none"
                  >
                    <title>{detail}</title>
                  </rect>
                </g>
              )
            })}
            <text x={pad.l + metricIndex * groupW + groupW / 2} y={height - 10} textAnchor="middle">{metric.label}</text>
          </g>
        )
      })}
    </svg>
  )
}

export default function App() {
  const [data, setData] = useState<Results | null>(null)
  const [fineTune, setFineTune] = useState<FineTune | null>(null)
  const [text, setText] = useState('My password reset link does nothing.')
  const [cell, setCell] = useState<{ row: number; column: number } | null>(null)
  const [intentPick, setIntentPick] = useState<string | null>(null)
  const [only, setOnly] = useState<string | null>(null)
  const [missSource, setMissSource] = useState<'model' | 'tune'>('model')
  const [caption, setCaption] = useState<string | null>(null)
  const [hoverCaption, setHoverCaption] = useState<string | null>(null)

  useEffect(() => {
    fetch('/results.json').then((response) => response.json()).then((payload: Results) => {
      setData(payload)
      setText(payload.examples[0]?.text ?? '')
    }).catch(() => setData(null))
    fetch('/finetune.json').then((response) => response.json()).then(setFineTune).catch(() => setFineTune(null))
  }, [])

  const guess = useMemo(() => (data ? predict(text, data.scorer) : null), [data, text])
  const listed = useMemo(() => {
    if (!data) return []
    if (!intentPick) return data.examples
    return data.examples.filter((row) => row.expected === intentPick)
  }, [data, intentPick])
  const cellRows = useMemo(() => {
    if (!data || !cell) return []
    return data.examples.filter((row) => row.expected === data.labels[cell.row] && row.predicted === data.labels[cell.column])
  }, [data, cell])

  if (!data || !guess) return <p className="lead">Loading the evaluation...</p>

  const series: Series[] = [
    { id: 'baseline', short: 'Baseline', name: data.baseline.name, color: '#8aa394', scores: data.baseline },
    { id: 'model', short: 'Logistic regression', name: data.model.name, color: '#1f6b4a', scores: data.model },
    ...(fineTune ? [{ id: 'tune', short: 'BERT-tiny', name: fineTune.name, color: '#c4843a', scores: fineTune }] : []),
  ]
  const perClass = data.labels.map((label, index) => {
    const row = data.confusion[index]
    const support = row.reduce((left, right) => left + right, 0)
    const correct = row[index]
    return { label, correct, support, recall: support ? correct / support : 0 }
  })
  const logisticRight = data.examples.filter((row) => row.expected === row.predicted).length
  const tuneRight = fineTune ? data.test_rows - fineTune.misses.length : null
  const misses = missSource === 'tune' && fineTune ? fineTune.misses : data.misses
  const defaultCaption = fineTune
    ? `${data.model.name} leads this test at accuracy ${data.model.accuracy.toFixed(3)} and macro F1 ${data.model.f1.toFixed(3)}. ${fineTune.name} ends at accuracy ${fineTune.accuracy.toFixed(3)} and macro F1 ${fineTune.f1.toFixed(3)} after ${fineTune.epochs} epochs.`
    : `${data.model.name} scores accuracy ${data.model.accuracy.toFixed(3)} against the baseline at ${data.baseline.accuracy.toFixed(3)}.`

  function chooseSeries(id: string) {
    setOnly((current) => (current === id ? null : id))
    if (id === 'tune' || id === 'model') setMissSource(id)
  }

  return (
    <>
      <header className="top">
        <strong>Ticket Language Lab</strong>
        <span>Click a bar to isolate a model. The logistic regression still scores whatever you type.</span>
      </header>
      <main className="layout">
        <section className="card span">
          <h2>Held-out scores</h2>
          <p className="plot-caption">{hoverCaption ?? caption ?? defaultCaption}</p>
          <ScorePlot
            series={series}
            only={only}
            onHover={setHoverCaption}
            onPick={(id, detail) => {
              chooseSeries(id)
              setCaption(detail)
            }}
          />
          <div className="legend">
            {series.map((serie) => (
              <button key={serie.id} type="button" className={only === serie.id ? 'on' : ''} aria-pressed={only === serie.id} onClick={() => chooseSeries(serie.id)}>
                <i style={{ background: serie.color }} />{serie.short}
              </button>
            ))}
          </div>
          <div className="model-cards">
            {series.map((serie) => (
              <button key={serie.id} type="button" className={only === serie.id ? 'on' : ''} aria-pressed={only === serie.id} onClick={() => chooseSeries(serie.id)}>
                <b>{serie.short}</b>
                <span>{serie.name}</span>
                {METRICS.map((metric) => (
                  <span key={metric.key}>{metric.label} {serie.scores[metric.key].toFixed(3)}</span>
                ))}
                {serie.id === 'tune' && fineTune && <span>Train loss {fineTune.train_loss} · {fineTune.epochs} epochs</span>}
              </button>
            ))}
          </div>
          <h2>Split and correct calls</h2>
          <div className="split" aria-label={`${data.train_rows} training sentences and ${data.test_rows} held-out sentences`}>
            <span className="train" style={{ flex: data.train_rows }}>Train {data.train_rows}</span>
            <span className="test" style={{ flex: data.test_rows }}>Test {data.test_rows}</span>
          </div>
          <div className="holdout">
            <button type="button" className={only === 'model' ? 'on' : ''} onClick={() => chooseSeries('model')}>
              <span>Logistic regression correct</span>
              <div className="track"><span style={{ width: `${(logisticRight / data.test_rows) * 100}%` }} /></div>
              <b>{logisticRight}/{data.test_rows}</b>
            </button>
            {tuneRight !== null && (
              <button type="button" className={only === 'tune' ? 'on' : ''} onClick={() => chooseSeries('tune')}>
                <span>BERT-tiny correct</span>
                <div className="track tune"><span style={{ width: `${(tuneRight / data.test_rows) * 100}%` }} /></div>
                <b>{tuneRight}/{data.test_rows}</b>
              </button>
            )}
          </div>
          <table>
            <thead>
              <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
            </thead>
            <tbody>
              {series.map((serie) => (
                <tr key={serie.id} className={only === serie.id ? 'on' : ''} onClick={() => chooseSeries(serie.id)}>
                  <td>{serie.name}</td>
                  <td>{serie.scores.accuracy.toFixed(3)}</td>
                  <td>{serie.scores.precision.toFixed(3)}</td>
                  <td>{serie.scores.recall.toFixed(3)}</td>
                  <td>{serie.scores.f1.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="card">
          <h1>Try a sentence</h1>
          <p className="lead">{data.cleaning} This box uses the fitted TF-IDF model. It does not run the fine-tuned network.</p>
          <textarea value={text} onChange={(event) => setText(event.target.value)} aria-label="Sentence" />
          <div className="bars">
            {guess.rows.map((row) => (
              <button
                className={intentPick === row.label ? 'metric on' : 'metric'}
                key={row.label}
                type="button"
                onClick={() => {
                  setIntentPick(intentPick === row.label ? null : row.label)
                  setCell(null)
                }}
              >
                <span>{pretty(row.label)}</span>
                <div className="track"><span style={{ width: `${row.share * 100}%` }} /></div>
                <b>{(row.share * 100).toFixed(0)}%</b>
              </button>
            ))}
          </div>
          <p className="muted">
            {guess.empty ? 'None of these words were in the training vocabulary, so the score is only the intercept.' : `Known words: ${guess.known.join(', ')}`}
          </p>
          <h2>Held-out sentences</h2>
          <div className="chips">
            <button type="button" className={!intentPick ? 'on' : ''} onClick={() => { setIntentPick(null); setCell(null) }}>
              All {data.examples.length}
            </button>
            {data.labels.map((label) => (
              <button
                key={label}
                type="button"
                className={intentPick === label ? 'on' : ''}
                onClick={() => { setIntentPick(intentPick === label ? null : label); setCell(null) }}
              >
                {pretty(label)} · {data.train_counts[label] ?? 0} train
              </button>
            ))}
          </div>
          <div className="chips">
            {listed.map((row) => (
              <button key={row.text} type="button" className={row.expected === row.predicted ? '' : 'miss'} onClick={() => setText(row.text)}>
                {row.expected === row.predicted ? 'Right' : 'Wrong'} · {row.text}
              </button>
            ))}
          </div>
        </section>
        <section className="card">
          <h2>Recall by true intent</h2>
          <p className="muted">Each class has the same support on this test. Click a row to list those sentences.</p>
          <div className="bars">
            {perClass.map((row) => (
              <button
                key={row.label}
                type="button"
                className={intentPick === row.label ? 'metric on' : 'metric'}
                onClick={() => {
                  if (intentPick === row.label) {
                    setIntentPick(null)
                    setCell(null)
                    return
                  }
                  const index = data.labels.indexOf(row.label)
                  setIntentPick(row.label)
                  setCell({ row: index, column: index })
                }}
              >
                <span>{pretty(row.label)}</span>
                <div className="track"><span style={{ width: `${row.recall * 100}%` }} /></div>
                <b>{row.correct}/{row.support}</b>
              </button>
            ))}
          </div>
          <h2>Confusion matrix</h2>
          <p className="muted">Rows are the true intent, columns the logistic regression prediction. Green is a correct call. Red is a miss.</p>
          <div className="heat-key">
            <span><i className="right" />Correct</span>
            <span><i className="wrong" />Miss</span>
          </div>
          <table>
            <thead>
              <tr>
                <th></th>
                {data.labels.map((label) => <th key={label}>{pretty(label)}</th>)}
              </tr>
            </thead>
            <tbody>
              {data.confusion.map((row, rowIndex) => (
                <tr key={data.labels[rowIndex]}>
                  <th>{pretty(data.labels[rowIndex])}</th>
                  {row.map((count, column) => (
                    <td key={data.labels[column]}>
                      <button
                        className={cell?.row === rowIndex && cell.column === column ? 'cell on' : 'cell'}
                        type="button"
                        style={heatStyle(count, rowIndex === column)}
                        onClick={() => {
                          const next = cell?.row === rowIndex && cell.column === column ? null : { row: rowIndex, column }
                          setCell(next)
                          setIntentPick(next ? data.labels[rowIndex] : null)
                        }}
                      >
                        {count}
                      </button>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {cell ? (
            cellRows.length === 0
              ? <p className="muted">No test sentence landed in this cell.</p>
              : (
                <div className="chips">
                  {cellRows.map((row) => (
                    <button key={row.text} type="button" onClick={() => setText(row.text)}>
                      {pretty(row.expected)} → {pretty(row.predicted)} · {row.text}
                    </button>
                  ))}
                </div>
              )
          ) : (
            <p className="muted">Click a cell to load the sentences in it.</p>
          )}
          <h2>Misses</h2>
          <div className="chips">
            <button type="button" className={missSource === 'model' ? 'on' : ''} onClick={() => chooseSeries('model')}>
              Logistic regression · {data.misses.length}
            </button>
            {fineTune && (
              <button type="button" className={missSource === 'tune' ? 'on' : ''} onClick={() => chooseSeries('tune')}>
                BERT-tiny · {fineTune.misses.length}
              </button>
            )}
          </div>
          <div className="chips">
            {misses.map((row) => (
              <button key={`${missSource}-${row.text}`} className="miss" type="button" onClick={() => setText(row.text)}>
                Expected {pretty(row.expected)}, predicted {pretty(row.predicted)} · {row.text}
              </button>
            ))}
          </div>
          {data.top_terms[intentPick ?? ''] && (
            <p className="muted">Strong training terms for {pretty(intentPick ?? '')}: {data.top_terms[intentPick ?? ''].slice(0, 5).join(', ')}.</p>
          )}
        </section>
      </main>
    </>
  )
}
