// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
// Adapted from Unsloth Studio's ImageDropzone for browser-only file input.
// See THIRD_PARTY.md. Desktop/gallery integration removed, byte limit added.
import { useCallback, useEffect, useRef, useState } from 'react'
import { Upload } from 'lucide-react'

export default function ImageDropzone({onChange, onError, disabled}) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)
  const selection = useRef(0)
  useEffect(() => () => { selection.current++ }, [disabled])
  const readFile = useCallback(file => {
    if (!file || disabled) return
    const claimed = ++selection.current
    if (!['image/jpeg','image/png','image/webp'].includes(file.type) || file.size>12*1024*1024) {
      onError('Choose a JPEG, PNG or WebP image up to 12 MB.')
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      if (claimed === selection.current) onChange(reader.result)
    }
    reader.onerror = () => {
      if (claimed === selection.current) onError('Could not read the image.')
    }
    reader.readAsDataURL(file)
  },[disabled,onChange,onError])

  return <>
    <input type="file" hidden ref={inputRef} accept="image/jpeg,image/png,image/webp"
      onChange={event => { readFile(event.target.files[0]); event.target.value='' }}/>
    <button className={'action upload' + (dragging?' dragging':'')} disabled={disabled}
      onClick={() => inputRef.current.click()}
      onDragOver={event => {event.preventDefault(); setDragging(true)}}
      onDragLeave={() => setDragging(false)}
      onDrop={event => {event.preventDefault(); setDragging(false); readFile(event.dataTransfer.files[0])}}>
      <Upload size={19}/>Upload image
    </button>
  </>
}
