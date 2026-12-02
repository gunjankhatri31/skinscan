import { useEffect, useState } from 'react';
import { analyseImage, ApiError, validateFile, type PredictionResult } from './api';
import ResultPanel from './components/ResultPanel';
import UploadPanel from './components/UploadPanel';

const NOTICE =
  'Research and educational prototype. Not a medical device. Do not use this result for diagnosis or treatment decisions.';

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  async function handleSelect(selected: File) {
    setResult(null);
    setError(null);

    const problem = validateFile(selected);
    if (problem) {
      setFile(null);
      setError(problem);
      return;
    }

    setFile(selected);
    setLoading(true);
    try {
      setResult(await analyseImage(selected));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'An unexpected error occurred. Please try again.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <header className="site-header">
        <div className="container">
          <h1>SkinScan</h1>
          <p className="subtitle">Melanoma screening research prototype</p>
        </div>
      </header>

      <main className="container">
        <p className="notice" role="note">
          <strong>Notice.</strong> {NOTICE}
        </p>

        <UploadPanel onSelect={handleSelect} disabled={loading} />

        {loading && (
          <p className="status" role="status">
            Analysing the image. This usually takes a few seconds.
          </p>
        )}

        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        {result && previewUrl && file && (
          <ResultPanel result={result} originalUrl={previewUrl} fileName={file.name} />
        )}
      </main>

      <footer className="site-footer">
        <div className="container">
          <p>
            Model: EfficientNet-B0 fine-tuned on the HAM10000 dataset (Tschandl, Rosendahl and Kittler, 2018), evaluated on
            lesion-level splits. Results are for research and education only.
          </p>
        </div>
      </footer>
    </>
  );
}
