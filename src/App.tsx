import { useEffect, useMemo, useState } from 'react'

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
  baseline: Scores
  model: Scores
  confusion: number[][]
  top_terms: Record<string, string[]>
  misses: Example[]
  examples: Example[]
  scorer: Scorer
  cleaning: string
}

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

export default function App() {
  const [data, setData] = useState<Results | null>(null)
  const [fineTune, setFineTune] = useState<FineTune | null>(null)
  const [text, setText] = useState('My password reset link does nothing.')
  const [cell, setCell] = useState<{ row: number; column: number } | null>(null)

  useEffect(() => {
    fetch('/results.json').then((response) => response.json()).then((payload: Results) => {
      setData(payload)
      setText(payload.examples[0]?.text ?? '')
    }).catch(() => setData(null))
    fetch('/finetune.json').then((response) => response.json()).then(setFineTune).catch(() => setFineTune(null))
  }, [])

  const guess = useMemo(() => (data ? predict(text, data.scorer) : null), [data, text])
  const shown = useMemo(() => {
    if (!data) return []
    if (!cell) return data.examples
    return data.examples.filter((row) => row.expected === data.labels[cell.row] && row.predicted === data.labels[cell.column])
  }, [data, cell])

  if (!data || !guess) return <p className="lead">Loading the evaluation...</p>

  return (
    <>
      <header className="top">
        <strong>Ticket Language Lab</strong>
        <span>The logistic regression scores a sentence in the browser.</span>
      </header>
      <main className="layout">
        <section className="card">
          <h1>Try a sentence</h1>
          <p className="lead">{data.cleaning} This box uses the fitted TF-IDF model. It does not run the fine-tuned network.</p>
          <textarea value={text} onChange={(event) => setText(event.target.value)} aria-label="Sentence" />
          <div className="bars">
            {guess.rows.map((row) => (
              <div className="bar" key={row.label}>
                <span>{pretty(row.label)}</span>
                <div className="track"><span style={{ width: `${row.share * 100}%` }} /></div>
                <b>{(row.share * 100).toFixed(0)}%</b>
              </div>
            ))}
          </div>
          <p className="muted">
            {guess.empty ? 'None of these words were in the training vocabulary, so the score is only the intercept.' : `Known words: ${guess.known.join(', ')}`}
          </p>
          <h2>Held-out sentences</h2>
          <div className="chips">
            {data.examples.map((row) => (
              <button key={row.text} type="button" className={row.expected === row.predicted ? '' : 'miss'} onClick={() => setText(row.text)}>
                {row.expected === row.predicted ? 'Right' : 'Wrong'} · {row.text}
              </button>
            ))}
          </div>
        </section>
        <section className="card">
          <h2>Scores</h2>
          <table>
            <thead>
              <tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
            </thead>
            <tbody>
              {[data.baseline, data.model, ...(fineTune ? [fineTune] : [])].map((row) => (
                <tr key={row.name}>
                  <td>{row.name}</td>
                  <td>{row.accuracy.toFixed(3)}</td>
                  <td>{row.precision.toFixed(3)}</td>
                  <td>{row.recall.toFixed(3)}</td>
                  <td>{row.f1.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {fineTune && (
            <p className="muted">
              The third row starts from pretrained {fineTune.name.replace('Fine-tuned ', '')} weights and trains for {fineTune.epochs} epochs on this CPU. Ending train loss {fineTune.train_loss}. It is below the logistic regression on this test.
            </p>
          )}
          <h2>Confusion matrix</h2>
          <p className="muted">Click a cell. Rows are the true intent, columns the logistic regression prediction.</p>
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
                        onClick={() => setCell(cell?.row === rowIndex && cell.column === column ? null : { row: rowIndex, column })}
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
            <div className="chips">
              {shown.length === 0 ? <p className="muted">No test sentence landed in this cell.</p> : shown.map((row) => (
                <button key={row.text} type="button" onClick={() => setText(row.text)}>
                  {pretty(row.expected)} → {pretty(row.predicted)} · {row.text}
                </button>
              ))}
            </div>
          ) : (
            <p className="muted">Click a cell to see the sentences in it.</p>
          )}
          {fineTune && (
            <>
              <h2>Fine-tune misses</h2>
              <div className="chips">
                {fineTune.misses.map((row) => (
                  <button key={row.text} className="miss" type="button" onClick={() => setText(row.text)}>
                    Expected {pretty(row.expected)}, predicted {pretty(row.predicted)} · {row.text}
                  </button>
                ))}
              </div>
            </>
          )}
        </section>
      </main>
    </>
  )
}
