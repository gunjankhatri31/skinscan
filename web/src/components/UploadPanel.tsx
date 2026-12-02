import { useRef, useState, type DragEvent } from 'react';

interface Props {
  onSelect: (file: File) => void;
  disabled: boolean;
}

export default function UploadPanel({ onSelect, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    const file = event.dataTransfer.files[0];
    if (file) onSelect(file);
  }

  const zoneClass = ['dropzone', dragging && 'dropzone--active', disabled && 'dropzone--disabled']
    .filter(Boolean)
    .join(' ');

  return (
    <section className="panel" aria-labelledby="upload-heading">
      <h2 id="upload-heading">Upload a lesion image</h2>
      <p className="muted">
        Use a dermatoscopic image in JPEG, PNG, or WebP format, up to 10 MB. The image is sent to the analysis
        service for this request only.
      </p>

      <div
        className={zoneClass}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <p>Drag an image here, or select a file.</p>
        <button
          type="button"
          className="button"
          disabled={disabled}
          onClick={() => inputRef.current?.click()}
        >
          Select file
        </button>
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          disabled={disabled}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onSelect(file);
            event.target.value = '';
          }}
        />
      </div>
    </section>
  );
}
