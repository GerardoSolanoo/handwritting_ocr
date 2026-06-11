import { useRef, useState } from 'react'
import { predictImage } from '../api/ocr'

type Status = 'idle' | 'dragging' | 'loading' | 'done' | 'error'

interface Props {
  onResult: (text: string) => void
  onError: (msg: string) => void
  onLoading: (loading: boolean) => void
}

export default function Dropzone({ onResult, onError, onLoading }: Props) {
  const [status, setStatus] = useState<Status>('idle')
  const [preview, setPreview] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  async function handleFile(file: File) {
    if (!file.type.match(/^image\/(jpeg|png)$/)) {
      onError('Solo se aceptan imágenes JPEG o PNG')
      return
    }
    setPreview(URL.createObjectURL(file))
    setStatus('loading')
    onLoading(true)
    try {
      const text = await predictImage(file)
      setStatus('done')
      onResult(text)
    } catch (e) {
      setStatus('error')
      onError(e instanceof Error ? e.message : 'Error desconocido')
    } finally {
      onLoading(false)
    }
  }

  function onDrop(e: React.DragEvent) {
    e.preventDefault()
    setStatus('idle')
    const file = e.dataTransfer.files[0]
    if (file) handleFile(file)
  }

  function onInputChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) handleFile(file)
  }

  return (
    <div>
      <div
        className="dropzone"
        data-state={status}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setStatus('dragging') }}
        onDragLeave={() => setStatus('idle')}
        onDrop={onDrop}
      >
        <span className="dropzone-icon">🖼️</span>
        <span className="dropzone-label">
          {status === 'dragging' ? 'Suelta la imagen aquí' : 'Arrastra o haz clic para subir'}
        </span>
        <span className="dropzone-hint">JPEG · PNG</span>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png"
        style={{ display: 'none' }}
        onChange={onInputChange}
      />

      {preview && <img src={preview} alt="preview" className="preview" />}
    </div>
  )
}
