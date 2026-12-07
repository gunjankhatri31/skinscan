import type { PredictionResult } from '../api';

interface Props {
  result: PredictionResult;
  originalUrl: string;
  fileName: string;
}

// Test-set figures from results/threshold_results.json
// (172 melanoma and 1,331 other lesion images).
const TEST_SET = {
  screening: { sensitivity: 87.2, otherFlagged: 22.3 },
  default: { sensitivity: 65.7, otherFlagged: 9.4 },
};

function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

function Outcome({ flagged }: { flagged: boolean }) {
  return flagged ? (
    <span className="badge badge--flag">Flagged for review</span>
  ) : (
    <span className="badge">Not flagged</span>
  );
}

export default function ResultPanel({ result, originalUrl, fileName }: Props) {
  const probability = result.melanoma_probability;
  const { screening, default: defaultThreshold } = result.thresholds;
  const heatmapUrl = result.heatmap_png_base64
    ? `data:image/png;base64,${result.heatmap_png_base64}`
    : null;

  return (
    <section className="panel" aria-labelledby="result-heading">
      <h2 id="result-heading">Analysis result</h2>
      <p className="muted file-name">File: {fileName}</p>

      <div className="image-pair">
        <figure>
          <img src={originalUrl} alt="Uploaded dermatoscopic image" />
          <figcaption>Uploaded image</figcaption>
        </figure>
        {heatmapUrl && (
          <figure>
            <img src={heatmapUrl} alt="Grad-CAM heatmap overlaid on the lesion" />
            <figcaption>
              Grad-CAM overlay showing where the network responded most strongly. At this resolution the map
              highlights broad areas, which can include surrounding skin, so it does not outline the lesion.
            </figcaption>
          </figure>
        )}
      </div>

      <div className="assessment">
        <h3>Estimated probability of melanoma</h3>
        <p className="probability-value">{percent(probability)}</p>

        <div
          className="probability-track"
          role="img"
          aria-label={`Probability ${percent(probability)}. Screening threshold ${screening.toFixed(2)}. Default threshold ${defaultThreshold.toFixed(2)}.`}
        >
          <div className="probability-fill" style={{ width: percent(probability, 2) }} />
          <span className="probability-marker" style={{ left: percent(screening, 2) }} />
          <span className="probability-marker" style={{ left: percent(defaultThreshold, 2) }} />
        </div>
        <div className="probability-scale">
          <span>0.00</span>
          <span>1.00</span>
        </div>
        <p className="muted">
          Markers show the screening threshold ({screening.toFixed(2)}) and the default threshold (
          {defaultThreshold.toFixed(2)}).
        </p>

        <table className="thresholds">
          <thead>
            <tr>
              <th scope="col">Threshold</th>
              <th scope="col">Value</th>
              <th scope="col">Outcome</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Screening</th>
              <td>{screening.toFixed(2)}</td>
              <td>
                <Outcome flagged={result.flagged_at_screening_threshold} />
              </td>
            </tr>
            <tr>
              <th scope="row">Default</th>
              <td>{defaultThreshold.toFixed(2)}</td>
              <td>
                <Outcome flagged={result.flagged_at_default_threshold} />
              </td>
            </tr>
          </tbody>
        </table>

        <div className="performance">
          <p>
            <strong>Test-set performance</strong> (172 melanoma and 1,331 other lesions):
          </p>
          <ul>
            <li>
              Screening threshold: {TEST_SET.screening.sensitivity}% of melanomas identified;{' '}
              {TEST_SET.screening.otherFlagged}% of other lesions flagged.
            </li>
            <li>
              Default threshold: {TEST_SET.default.sensitivity}% of melanomas identified;{' '}
              {TEST_SET.default.otherFlagged}% of other lesions flagged.
            </li>
          </ul>
        </div>

        <p className="note">
          This is an estimate from a research model, not a diagnosis. A flag means the lesion should be reviewed by a
          clinician. A result of "Not flagged" does not rule out melanoma. If you are concerned about a skin lesion,
          consult a dermatologist.
        </p>
      </div>
    </section>
  );
}
