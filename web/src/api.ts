export interface PredictionResult {
  melanoma_probability: number;
  flagged_at_default_threshold: boolean;
  flagged_at_screening_threshold: boolean;
  thresholds: { default: number; screening: number };
  disclaimer: string;
  heatmap_png_base64?: string;
}

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

const API_URL: string = import.meta.env.VITE_API_URL || '/api';

export class ApiError extends Error {}

export function validateFile(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return 'Upload a JPEG, PNG, or WebP image.';
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return 'The image must be 10 MB or smaller.';
  }
  return null;
}

export async function analyseImage(file: File): Promise<PredictionResult> {
  const form = new FormData();
  form.append('file', file);

  const response = await fetch(`${API_URL}/predict?heatmap=true`, {
    method: 'POST',
    body: form,
  }).catch((): never => {
    throw new ApiError(
      'The analysis service could not be reached. Check that the API is running.',
    );
  });

  if (!response.ok) {
    let message = `The analysis failed (HTTP ${response.status}).`;
    if (response.status >= 500) {
      message = `The analysis service returned an error (HTTP ${response.status}). Check that the API is running.`;
    }
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') {
        message = body.detail;
      }
    } catch {
      // The response was not JSON, so keep the message above.
    }
    throw new ApiError(message);
  }

  return (await response.json()) as PredictionResult;
}
