import { useEffect, useState } from 'react'

type Scores = { name: string; accuracy: number; precision: number; recall: number; f1: number }
type Miss = { text: string; expected: string; predicted: string }
type FineTune = Scores & { train_loss: number; epochs: number; misses: Miss[] }
type Results = {
  train_rows: number
  test_rows: number
  labels: string[]
  baseline: Scores
  model: Scores
  confusion: number[][]
  top_terms: Record<string, string[]>
  misses: Miss[]
  cleaning: string
}

const pretty = (value: string) => value.replaceAll('_', ' ')

export default function App() {
  const [data, setData] = useState<Results | null>(null)
  const [fineTune, setFineTune] = useState<FineTune | null>(null)

  useEffect(() => {
    fetch('/results.json')
      .then((response) => response.json())
      .then((payload: Results) => setData(payload))
      .catch(() => setData(null))
    fetch('/finetune.json')
      .then((response) => response.json())
      .then((payload: FineTune) => setFineTune(payload))
      .catch(() => setFineTune(null))
  }, [])

  if (!data) return <p className="lead">Loading the evaluation...</p>

  return (
    <>
      <header className="top">
        <strong>Ticket Language Lab</strong>
        <span>Train split, baseline, and a held-out test</span>
      </header>
      <main>
        <p className="lead">
          {data.train_rows} training sentences, {data.test_rows} test sentences. {data.cleaning}
        </p>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1</th>
            </tr>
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
            The third row starts from pretrained {fineTune.name.replace('Fine-tuned ', '')} weights and trains for {fineTune.epochs} epochs on this CPU. Ending train loss {fineTune.train_loss}.
          </p>
        )}
        <h2>Confusion matrix</h2>
        <p className="muted">Rows are the true intent. Columns are the prediction, in the order {data.labels.map(pretty).join(', ')}.</p>
        <table>
          <thead>
            <tr>
              <th></th>
              {data.labels.map((label) => (
                <th key={label}>{pretty(label)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.confusion.map((row, index) => (
              <tr key={data.labels[index]}>
                <th>{pretty(data.labels[index])}</th>
                {row.map((count, column) => (
                  <td key={data.labels[column]}>{count}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <h2>Words the model leaned on</h2>
        {data.labels.map((label) => (
          <p key={label}>
            <b>{pretty(label)}:</b> {(data.top_terms[label] ?? []).join(', ')}
          </p>
        ))}
        <h2>Test sentences it got wrong</h2>
        <ul>
          {data.misses.map((miss) => (
            <li key={miss.text}>
              “{miss.text}” Expected {pretty(miss.expected)}, predicted {pretty(miss.predicted)}.
            </li>
          ))}
        </ul>
      </main>
    </>
  )
}
