// example/rivet_ana/XSCAPE_AUAU_RAA.cc
//
// The Au+Au 200 GeV (0-10 %) R_AA observables of the one-stage validation
// (example/analysis/AuAu-RHIC/auau_raa.py) as a Rivet analysis, with JETSCAPE's hadron-level
// hole subtraction (arXiv:2204.01163, eq. 28): the holes are the hadrons with status 120
// (Colorless's negative pass, stored with E > 0).
//   - spectra: positive (status 1) minus hole (status 120) hadrons;
//   - jets: anti-kT of the positive hadrons; the jet's transverse momentum minus the summed
//     transverse momenta of the hole hadrons (of the same selection) within dR < R of the axis:
//     pT = |(px_jet - sum px_hole, py_jet - sum py_hole)|;
//   - every jet spectrum also without the subtraction (suffix _raw).
// Run it on the Au+Au files and on the p+p reference (which has no holes) and divide the two
// with raa_from_yoda.py.  Same observables, bins and cuts as auau_raa.py:
//   pion       (pi+ + pi-)/2, |eta| < 0.35 (PHENIX's pi0 bins)
//   had        charged hadrons, |eta| < 1
//   pion_star  (pi+ + pi-)/2, |y| < 0.5 (STAR, 1110.0579)
//   had_star   (h+ + h-)/2, |eta| < 0.5 (STAR, nucl-ex/0305015)
//   chjet_RXX  charged jets R = 0.2, 0.3, 0.4: constituents pT > 0.2 GeV, |eta| < 1, |eta_jet| < 1 - R;
//              _lead5: a charged hadron with pT > 5 GeV within dR < R of the axis (STAR's cut)
//   fjet_R04   full jets R = 0.4 (visible particles), |eta_jet| < 0.5 (2204.01163 Fig. 15)
// Histograms are cross sections per bin [pb] (not divided by the bin width), as auau_raa.py's.
//
// Convert the hard event only (hadrons_to_hepmc3.py --no-bulk, or files without bulk): these
// observables, like the validation's, have no background subtraction other than the holes.
//
// DECAY HISTORY: at present only HepMC3 files made from the hadron files with
// example/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py (jetscape.hepmc3_out) carry the full decay
// history; the HepMC3 writers of the C++ X-SCAPE / JETSCAPE framework do not yet.  This
// analysis uses final particles only.  Model results, not vetted.
#include "Rivet/Analysis.hh"
#include "Rivet/Projections/FinalState.hh"

namespace Rivet {

  class XSCAPE_AUAU_RAA : public Analysis {
  public:
    RIVET_DEFAULT_ANALYSIS_CTOR(XSCAPE_AUAU_RAA);

    void init() {
      declare(FinalState(Cuts::abseta < 1.0), "FS");          // status 1 within |eta| < 1
      const vector<double> pi_edges = {5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 12, 14, 16, 18, 20};
      const vector<double> had_edges = {5, 6, 7, 8, 10, 12, 15, 20, 25};
      const vector<double> star_pi_edges = {5, 5.5, 6, 6.5, 7, 8, 10, 12, 15};
      const vector<double> star_h_edges = {5.1, 6, 7, 8, 9, 10, 12, 15};
      const vector<double> chj_edges = {8, 10, 12, 14, 16, 20, 25, 30};
      const vector<double> fj_edges = {10, 15, 20, 25, 30, 35, 40, 50};
      book(_h["pion"], "pion", pi_edges);
      book(_h["had"], "had", had_edges);
      book(_h["pion_star"], "pion_star", star_pi_edges);
      book(_h["had_star"], "had_star", star_h_edges);
      for (const string& r : vector<string>{"02", "03", "04"})
        for (const string& sfx : vector<string>{"", "_raw", "_lead5", "_lead5_raw"})
          book(_h["chjet_R" + r + sfx], "chjet_R" + r + sfx, chj_edges);
      book(_h["fjet_R04"], "fjet_R04", fj_edges);
      book(_h["fjet_R04_raw"], "fjet_R04_raw", fj_edges);
    }

    static double dR(double eta1, double phi1, double eta2, double phi2) {
      return sqrt(sqr(eta1 - eta2) + sqr(deltaPhi(phi1, phi2)));   // pseudorapidity, as auau_raa.py
    }

    // anti-kT jets of the positive particles, each with its hole-subtracted pT; fills the spectra
    void jets(const Particles& pos, const Particles& neg, double R, double ptmin, double etamax,
              const string& key, bool lead5) {
      PseudoJets in;
      for (const Particle& p : pos) in.push_back(p.pseudojet());
      fastjet::ClusterSequence cs(in, fastjet::JetDefinition(fastjet::antikt_algorithm, R));
      for (const fastjet::PseudoJet& j : cs.inclusive_jets(ptmin)) {
        const double jeta = j.pseudorapidity(), jphi = j.phi();
        if (fabs(jeta) >= etamax) continue;
        double sx = 0, sy = 0;
        for (const Particle& h : neg)
          if (dR(h.eta(), h.phi(), jeta, jphi) < R) { sx += h.px(); sy += h.py(); }
        const double ptsub = sqrt(sqr(j.px() - sx) + sqr(j.py() - sy));
        _h[key]->fill(ptsub);
        _h[key + "_raw"]->fill(j.pt());
        if (!lead5) continue;
        bool lead = false;
        for (const Particle& p : pos)
          if (p.pT() > 5.0 && dR(p.eta(), p.phi(), jeta, jphi) < R) { lead = true; break; }
        if (lead) {
          _h[key + "_lead5"]->fill(ptsub);
          _h[key + "_lead5_raw"]->fill(j.pt());
        }
      }
    }

    void analyze(const Event& event) {
      // positive particles: status 1; holes: status 120 (final hole hadrons), |eta| < 1
      const Particles& pos = apply<FinalState>(event, "FS").particles();
      Particles neg;
      for (ConstGenParticlePtr gp : HepMCUtils::particles(event.genEvent())) {
        if (gp->status() != 120) continue;
        Particle h(gp);
        if (h.abseta() < 1.0) neg.push_back(h);
      }
      // hadron spectra: positive - holes
      for (int pass : {0, 1}) {
        const Particles& ps = pass ? neg : pos;
        const double s = pass ? -1.0 : 1.0;
        for (const Particle& p : ps) {
          const double pt = p.pT()/GeV;
          if (p.abspid() == PID::PIPLUS) {
            if (p.abseta() < 0.35) _h["pion"]->fill(pt, 0.5*s);
            if (p.absrap() < 0.5) _h["pion_star"]->fill(pt, 0.5*s);
          }
          if (p.isCharged()) {
            _h["had"]->fill(pt, s);
            if (p.abseta() < 0.5) _h["had_star"]->fill(pt, 0.5*s);
          }
        }
      }
      // jets: constituents pT > 0.2 GeV; charged jets of charged particles (holes: charged ones),
      // full jets of visible particles (holes: visible ones)
      Particles cpos, cneg, vpos, vneg;
      for (const Particle& p : pos) if (p.pT() > 0.2*GeV) {
        if (p.isCharged()) cpos.push_back(p);
        if (p.isVisible()) vpos.push_back(p);
      }
      for (const Particle& p : neg) if (p.pT() > 0.2*GeV) {
        if (p.isCharged()) cneg.push_back(p);
        if (p.isVisible()) vneg.push_back(p);
      }
      jets(cpos, cneg, 0.2, 4.0, 0.8, "chjet_R02", true);
      jets(cpos, cneg, 0.3, 4.0, 0.7, "chjet_R03", true);
      jets(cpos, cneg, 0.4, 4.0, 0.6, "chjet_R04", true);
      jets(vpos, vneg, 0.4, 5.0, 0.5, "fjet_R04", false);
    }

    void finalize() {
      // reentrant: cross section per bin [pb] from crossSection() and sumW() only, so
      // rivet-merge of the pTHat windows (no -e) sums sigma_k / N_k-weighted windows
      for (auto& kv : _h) scale(kv.second, crossSection()/picobarn/sumW());
    }

  private:
    map<string, Histo1DPtr> _h;
  };

  RIVET_DECLARE_PLUGIN(XSCAPE_AUAU_RAA);
}
