import numpy as np

sample_rate = 48000
bit_rate = 4800
samples_per_symbol = sample_rate // bit_rate   
frequency_deviation = bit_rate / 2             
modulation_index = 2 * frequency_deviation / bit_rate  

def modulate(bits):
    symbols   = 2 * np.asarray(bits, dtype=int) - 1              
    held      = np.repeat(symbols, samples_per_symbol)           
    frequency = held * frequency_deviation                        
    step      = 2 * np.pi * frequency / sample_rate             
    phase     = np.cumsum(step)                                 
    return np.exp(1j * phase)                                   

def demodulate(iq):
    n        = np.arange(samples_per_symbol)
    tone0    = np.exp(-2j * np.pi * -frequency_deviation * n / sample_rate)   
    tone1    = np.exp(-2j * np.pi * +frequency_deviation * n / sample_rate)  
    nsym     = len(iq) // samples_per_symbol                                
    symbols  = np.reshape(iq[:nsym * samples_per_symbol], (nsym, samples_per_symbol))   
    energy0  = np.abs(symbols @ tone0)                                       
    energy1  = np.abs(symbols @ tone1)
    return (energy1 > energy0).astype(np.uint8)       

def findPreamble(samples):
    freqs = np.zeros(len(samples))
    for i in range(1, len(samples)):
        deltaAngle = np.angle(samples[i] * np.conj(samples[i-1]))
        freqs[i] = deltaAngle * sample_rate / (2 * np.pi)


    nsym  = len(freqs) // samples_per_symbol       
    tones = freqs[:nsym * samples_per_symbol].reshape(nsym, samples_per_symbol).mean(axis=1)

    ref_tones = np.tile([1, -1], len(tones) // 2) #Array of alternating bits, the ideal scenario

    score = np.dot(tones, ref_tones) / (np.linalg.norm(tones) * np.linalg.norm(ref_tones))   # -1..1
    percent = score * 100   

    return percent > 0.9

def frequencyOffset(samples):
    freqs = np.angle(samples[1:] * np.conj(samples[:-1])) * sample_rate / (2 * np.pi)
    return freqs.mean()