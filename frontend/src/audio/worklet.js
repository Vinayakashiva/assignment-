/**
 * AudioWorkletProcessor that mixes input to mono, downsamples from AudioContext
 * sampleRate to 16 kHz PCM16, and posts ~250ms (4000-sample) chunks + RMS levels.
 */
class Pcm16DownsamplerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 4000; // 250ms at 16 kHz
    this.outBuffer = new Int16Array(this.chunkSamples);
    this.outOffset = 0;

    // Resampling state across 128-frame render quanta
    this.ratio = sampleRate / this.targetRate;
    this.fractionalIndex = 0;
    this.prevSample = 0;
    this.hasPrev = false;

    this.meterCounter = 0;
    this.meterAccumulator = 0;

    this.port.onmessage = (event) => {
      if (event.data?.type === "flush" && this.outOffset > 0) {
        const tail = this.outBuffer.slice(0, this.outOffset);
        this.outOffset = 0;
        this.port.postMessage({ type: "audio", buffer: tail.buffer }, [tail.buffer]);
      }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || input[0].length === 0) {
      return true;
    }

    // Mix all channels down to mono float32
    const frameCount = input[0].length;
    const mono = new Float32Array(frameCount);
    const channelCount = input.length;
    let sumSq = 0;

    for (let i = 0; i < frameCount; i++) {
      let sum = 0;
      for (let ch = 0; ch < channelCount; ch++) {
        sum += input[ch][i] || 0;
      }
      const val = sum / channelCount;
      mono[i] = val;
      sumSq += val * val;
    }

    const rms = Math.sqrt(sumSq / frameCount);
    this.meterAccumulator += rms;
    this.meterCounter += 1;

    // Send smooth UI meter updates ~every 6 quanta (~16-20ms at 48kHz -> ~80ms every 25 quanta)
    if (this.meterCounter >= 12) {
      const avgRms = this.meterAccumulator / this.meterCounter;
      this.port.postMessage({ type: "level", rms: avgRms });
      this.meterCounter = 0;
      this.meterAccumulator = 0;
    }

    // Resample via linear interpolation
    if (sampleRate === this.targetRate) {
      for (let i = 0; i < frameCount; i++) {
        this.pushPcmSample(mono[i]);
      }
    } else {
      let pos = this.fractionalIndex;
      while (pos < frameCount) {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const s0 = idx === 0 && this.hasPrev && pos < 0 ? this.prevSample : mono[idx];
        const s1 = idx + 1 < frameCount ? mono[idx + 1] : mono[idx];
        const interp = s0 + (s1 - s0) * frac;
        this.pushPcmSample(interp);
        pos += this.ratio;
      }
      this.fractionalIndex = pos - frameCount;
      this.prevSample = mono[frameCount - 1];
      this.hasPrev = true;
    }

    return true;
  }

  pushPcmSample(floatVal) {
    const clamped = Math.max(-1, Math.min(1, floatVal));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    this.outBuffer[this.outOffset++] = int16;

    if (this.outOffset >= this.chunkSamples) {
      const completed = this.outBuffer;
      this.outBuffer = new Int16Array(this.chunkSamples);
      this.outOffset = 0;
      this.port.postMessage({ type: "audio", buffer: completed.buffer }, [completed.buffer]);
    }
  }
}

registerProcessor("pcm16-downsampler", Pcm16DownsamplerProcessor);
