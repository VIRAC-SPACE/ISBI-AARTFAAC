#include "Correlator/Filter.h"

#include <stdexcept>


ppf::FilterArgs Filter::filterArgs(const CorrelatorParset &ps, bool mirror)
{
  ppf::FilterArgs args {
    .nrReceivers                  = ps.nrStations(),
    .nrChannels                   = ps.nrChannelsPerSubband(),
    .nrSamplesPerChannel          = ps.nrSamplesPerChannel(),
    .nrPolarizations              = ps.nrPolarizations(),
    .input                        = ppf::FilterArgs::Input {
	.sampleFormat             = ppf::FilterArgs::Format::i8,
	.isPurelyReal             = true,
    },
    .firFilter                    = ppf::FilterArgs::FIR_Filter {
	.nrTaps                   = NR_TAPS,
	.sampleFormat             = ppf::FilterArgs::Format::fp32,
    },
    .fft                          = ppf::FilterArgs::FFT {
	.sampleFormat             = ppf::FilterArgs::Format::fp32,
	.shift                    = false,
	.mirror                   = mirror,
    },
    .output                       = ppf::FilterArgs::Output {
	.sampleFormat             = ppf::FilterArgs::Format::fp16,
    },
  };

  // The filter now requires nrSamplesPerChannel to be a multiple of
  // nrTimesPerIteration (and that to be a multiple of the 4-sample fp16 output
  // store).  The old library hard-wired 16 and silently skipped the remainder
  // (e.g. the last 8 spectra of every block for -t125000).  Use the largest of
  // 16/8/4 that divides; -t is already a multiple of 8 for the TCC.
  for (unsigned nrTimesPerIteration : { 16U, 8U, 4U })
    if (args.nrSamplesPerChannel % nrTimesPerIteration == 0) {
      args.nrTimesPerIteration = nrTimesPerIteration;
      break;
    }

  // Lower-sideband (mirrored) subbands need conj(X[N - k]) == X[N + k], not
  // just X[N - k]: the conjugation is what makes the phase follow sky
  // frequency, so that the fringe stopping below rotates the right way.  The
  // old libfilter got it implicitly by negating alternate FIR weights for
  // real input; since gpu-filter d899a42 fft.mirror is a pure index mirror,
  // so conjugate explicitly, BEFORE the delay correction.
  if (mirror)
    args.corrections.emplace_back(ppf::Correction(
      "[](cuda::std::complex<float> sample, unsigned, unsigned, unsigned, unsigned) {\n"
      "  return cuda::std::complex<float>(sample.real(), -sample.imag());\n"
      "}"));

  // Delay compensation (fractional delay + fringe stopping) is now a generic
  // post-filter correction; it expects { const float *delayPoly,
  // float firstChannelCenterFrequency } as per-launch kernel arguments.
  if (ps.delayCompensation())
    args.corrections.emplace_back(ppf::Delays(ps.subbandBandwidth(), 1 /* polynomialOrder */, false /* separatePerPolarization */, args.nrChannels));

  return args;
}


Filter::Filter(const cu::Device &device, const CorrelatorParset &ps, bool mirror) :
  ps(ps),
  filter(device, filterArgs(ps, mirror))
{
}


void Filter::launchAsync(cu::Stream &stream,
                         cu::DeviceMemory &devOutSamples,
                         const cu::DeviceMemory &devInSamples,
                         PerformanceCounter &counter,
                         const std::optional<const cu::DeviceMemory> &devDelays,
                         const std::optional<double> subbandCenterFrequency) {
  PerformanceCounter::Measurement measurement(counter, stream, filter.nrOperations(), 0, 0);

  if (ps.delayCompensation()) {
    if (!devDelays || !subbandCenterFrequency)
      throw std::invalid_argument("delay compensation requires delays and a subband center frequency");

    // Same convention the old libfilter applied internally: channel 0 is
    // centered half a subband below the subband center.
    const float *delayPoly                   = reinterpret_cast<const float *>(static_cast<CUdeviceptr>(*devDelays));
    float        firstChannelCenterFrequency = *subbandCenterFrequency - .5 * ps.subbandBandwidth();

    filter.launchAsync(stream, devOutSamples, devInSamples, { &delayPoly, &firstChannelCenterFrequency });
  } else {
    filter.launchAsync(stream, devOutSamples, devInSamples);
  }
}
