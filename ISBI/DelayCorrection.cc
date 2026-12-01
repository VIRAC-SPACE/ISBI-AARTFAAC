#include "Common/Config.h"
#include "ISBI/DelayCorrection.h"

#include <fstream>
#include <map>
#include <vector>
#include <cstdint>
#include <cmath>

std::vector<std::map<int64_t, double>> DelayCorrection::readDelayFile() const {
  std::ifstream delayFile(ps.delayFile(), std::ios::binary);
  if (!delayFile.is_open()) {
    throw std::runtime_error("Could not open delay file: " + ps.delayFile());
  }

  std::vector<std::map<int64_t, double>> delays;
  delays.reserve(ps.nrStations());

  for (unsigned station = 0; station < ps.nrStations(); ++station) {
    uint32_t n;
    delayFile.read(reinterpret_cast<char*>(&n), sizeof(uint32_t));

    std::map<int64_t, double> stationDelays;

    for (unsigned i = 0; i < n; ++i) {
      int64_t ts;
      double delay;

      delayFile.read(reinterpret_cast<char*>(&ts), sizeof(int64_t));
      delayFile.read(reinterpret_cast<char*>(&delay), sizeof(double));

      stationDelays[ts] = delay;
    }

    delays.push_back(std::move(stationDelays));
  }

  return delays;
}

DelayCorrection::DelayCorrection(const ISBI_Parset &ps) :
  ps(ps),
  rawDelays(readDelayFile()),
  referenceStation(0) {}

double DelayCorrection::getDelayAt(const int64_t &timestamp, unsigned station) const {
  if (rawDelays[station].empty()) {
    throw std::runtime_error("Delay map is empty.");
  }

  auto upper = rawDelays[station].lower_bound(timestamp);

  if (upper != rawDelays[station].end() && upper->first == timestamp) {
    return upper->second;
  }

  if (upper == rawDelays[station].begin()) {
    throw std::runtime_error("Timestamp is before available data raneg.");
  }

  if (upper == rawDelays[station].end()) {
    throw std::runtime_error("Timestamp is after available data range.");
  }

  auto lower = std::prev(upper);

  int64_t t1 = lower->first;
  int64_t t2 = upper->first;
  double v1 = lower->second;
  double v2 = upper->second;

  double ratio = static_cast<double>(timestamp - t1) / (t2 - t1);

  return v1 + ratio * (v2 - v1);
}

std::vector<DelayCorrection::StationDelay> DelayCorrection::stationDelays(const TimeStamp &time) const {
  std::vector<DelayCorrection::StationDelay> result(ps.nrStations());

  // The filter kernel applies delay(k) = d0 + d1 * k to output channel sample
  // k. That sample is a polyphase-filter output over the NR_TAPS FFT windows
  // [time + (k - NR_TAPS + 1) C, time + (k + 1) C), C = channels before the
  // filter, whose centre lies (NR_TAPS - 2) C / 2 before time + k C. So d0 must
  // be the delay at time - (NR_TAPS - 2) C / 2, not at the block start; using
  // the block start evaluates every delay 7 x 512 samples (56 us at 64 MS/s)
  // late, a phase error of (relative delay rate) x 56 us x f_sky.
  const int64_t pfbCentreOffset = (int64_t) (NR_TAPS - 2) * ps.nrChannelsPerSubbandBeforeFilter() / 2;
  const TimeStamp startTime = time - pfbCentreOffset;
  TimeStamp endTime = startTime + ps.nrSamplesPerSubbandBeforeFilter();
  double Fs = (double)ps.sampleRate();
  double N = (double)ps.nrSamplesPerChannel();

  // The delay table is indexed by GEOCENTRIC time: a wavefront that reaches
  // the geocentre at t_geo reaches station s at t_geo + tau_s(t_geo). The
  // reference station is read unshifted, so `time` is the reference station's
  // LOCAL sample time, and the matching geocentric time is
  // t_geo = time - tau_ref(t_geo). Looking the table up at `time` instead
  // evaluates every relative delay tau_ref away from where it belongs, an
  // error of (relative delay rate) x tau_ref: ~15 ms x 1.7e-7 s/s = 2.6 ns on
  // n26l2 Ef-Hh, and tens of ns on fast intercontinental baselines. One
  // fixed-point iteration is enough: tau_ref changes by ~1e-6 s/s, so the
  // second pass would move t_geo by tens of picoseconds.
  auto geocentric = [&](const TimeStamp &local) -> int64_t {
    double tauRef = getDelayAt(local, referenceStation);
    int64_t geo = (int64_t) local - std::llround(tauRef * Fs);
    tauRef = getDelayAt(geo, referenceStation);
    return (int64_t) local - std::llround(tauRef * Fs);
  };

  const int64_t geoStart = geocentric(startTime);
  const int64_t geoEnd = geocentric(endTime);

  for (unsigned station = 0; station < ps.nrStations(); ++station) {
    double delayAtStart = getDelayAt(geoStart, station);
    double delayAtEnd = getDelayAt(geoEnd, station);

    if (station != referenceStation) {
      double delayAtStartRef = getDelayAt(geoStart, referenceStation);
      double delayAtEndRef = getDelayAt(geoEnd, referenceStation);

      delayAtStart -= delayAtStartRef;
      delayAtEnd -= delayAtEndRef;
    } else {
      delayAtStart = 0.0;
      delayAtEnd = 0.0;
    }

    double delaySamplesAtStart = delayAtStart * Fs;

    // Integer part per block, so the fractional remainder handed to the filter
    // kernel stays within +-0.5 sample. The integer part may change between
    // blocks: the sky-frequency phase that a sample shift does not supply is
    // restored after correlation (CorrelatorWorkQueue::correctIntegerDelayPhase),
    // so there is no phase jump when it does.
    int64_t integerDelay = static_cast<int64_t>(std::llround(delaySamplesAtStart));
    double fractionalDelay = delaySamplesAtStart - static_cast<double>(integerDelay);

    double d0 = fractionalDelay / Fs;
    double d1 = (delayAtEnd - delayAtStart) / N;

    result[station].integerSamples = integerDelay;
    result[station].d0 = -static_cast<float>(d0);
    result[station].d1 = -static_cast<float>(d1);
  }

  return result;
}


