// plot_scan_hists.C -- draw the liquefier scan's figures from liquefier_scan_hists.root
// (scan_hists.py) and save them as ROOT canvases and images.  Model results, not vetted.
//
//   root -l -b -q 'plot_scan_hists.C("liquefier_scan_hists.root")'
//   root -l -b -q 'plot_scan_hists.C("liquefier_scan_hists.root", "outdir", "fig4,fig4e", "png,pdf")'
//
// Writes outdir/liquefier_scan_canvases.root (one TCanvas per figure, named like the figure)
// and outdir/<fig>.png (and .pdf ...).  outdir defaults to the input file's directory.
//
// The file is laid out as figN/<panel>/{top,bottom}/<series> with TObjString options per panel
// (scan_hists.py), so this macro holds no physics: it draws what the file says.
//   top     the per-event distributions, one series per setting (or parton, observable ...)
//   bottom  each setting against the baseline (ratio or difference, paired), if present
// Panel options: logy, xmin/xmax, ymin/ymax, hline=<y>, legend (legx=<x0>, legpos=tl), labels (bin labels on x),
// colz with zsym=<max> (TH2), style=line|band (top), rstyle=band, rline=<y>, rmin/rmax, rlog.
// A series name "name__dashed" is drawn with a dashed line.  Bins with content and error 0 are
// masked (not resolved, as in the matplotlib figures) and not drawn.  Errors: bootstrap over jobs.

#include <TCanvas.h>
#include <TColor.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TGraphErrors.h>
#include <TH1.h>
#include <TH2.h>
#include <TKey.h>
#include <TLatex.h>
#include <TLegend.h>
#include <TLine.h>
#include <TObjString.h>
#include <TPad.h>
#include <TROOT.h>
#include <TStyle.h>
#include <TSystem.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace lsplot {

using Opts = std::map<std::string, std::string>;

Opts ParseOpts(const TString &s) {
  Opts o;
  TObjArray *tok = s.Tokenize(";");
  for (int i = 0; i < tok->GetEntries(); ++i) {
    TString t = ((TObjString *)tok->At(i))->GetString().Strip(TString::kBoth);
    if (t.IsNull()) continue;
    int eq = t.Index("=");
    if (eq < 0) o[t.Data()] = "1";
    else o[TString(t(0, eq)).Data()] = TString(t(eq + 1, t.Length())).Data();
  }
  delete tok;
  return o;
}

bool Has(const Opts &o, const char *k) { return o.count(k) > 0; }
double Num(const Opts &o, const char *k, double def) {
  auto it = o.find(k);
  return it == o.end() ? def : atof(it->second.c_str());
}

TString ReadString(TDirectory *d, const char *name) {
  auto *s = dynamic_cast<TObjString *>(d->Get(name));
  return s ? s->GetString() : TString("");
}

// the matplotlib figures' colours (fixed categorical order), and the other series
int Colour(const std::string &name, int i) {
  static const std::map<std::string, const char *> c = {
      {"baseline", "#222222"},         {"frame_lab", "#257de0"},       {"frame_fluid", "#f47230"},
      {"tau_delay_0p5", "#00b894"},    {"tau_delay_2p0", "#f2a600"},   {"d_diff_0p04", "#ee7fac"},
      {"e_threshold_1p0", "#008a17"},  {"e_threshold_3p0", "#6a4ce2"}, {"bulk", "#9c9c9c"},
      {"baseline_y0", "#9c9c9c"},      {"quark_20GeV", "#257de0"},     {"quark_40GeV", "#257de0"},
      {"gluon_20GeV", "#f47230"},      {"gluon_40GeV", "#f47230"},     {"obs_E_drop", "#257de0"},
      {"obs_dE8", "#f47230"},          {"obs_N_ch", "#00b894"},        {"obs_sumpt_near", "#f2a600"},
      {"surviving", "#9c9c9c"},        {"surv_plus_droplets", "#9dc8f7"},
      {"surv_plus_hadrons", "#257de0"}, {"surv_plus_fluid_end", "#f47230"},
      {"hadrons", "#222222"},          {"bulk_ratio", "#9c9c9c"},          {"change", "#222222"}};
  static const char *pal[] = {"#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                              "#6a4ce2", "#222222"};
  auto it = c.find(name);
  return TColor::GetColor(it != c.end() ? it->second : pal[i % 8]);
}

std::map<std::string, std::string> gLegend;

std::string BaseName(const std::string &n, bool *dashed) {
  size_t p = n.find("__");
  *dashed = p != std::string::npos && n.substr(p + 2) == "dashed";
  return p == std::string::npos ? n : n.substr(0, p);
}

std::vector<TH1 *> Series(TDirectory *d, std::vector<std::string> *names) {
  std::vector<TH1 *> out;
  if (!d) return out;
  TIter next(d->GetListOfKeys());
  while (auto *k = (TKey *)next()) {
    auto *h = dynamic_cast<TH1 *>(k->ReadObj());
    if (!h) continue;
    h->SetDirectory(nullptr);
    out.push_back(h);
    names->push_back(k->GetName());
  }
  return out;
}

// the bins to draw (content and error not both 0); band: x errors = half the bin width
TGraphErrors *ToGraph(TH1 *h, bool band, bool keepEmpty, std::vector<int> *bins) {
  auto *g = new TGraphErrors();
  for (int b = 1; b <= h->GetNbinsX(); ++b) {
    double v = h->GetBinContent(b), e = h->GetBinError(b);
    if (v == 0 && e == 0 && !keepEmpty) continue;
    if (!std::isfinite(v)) continue;
    bins->push_back(b);
    int n = g->GetN();
    g->SetPoint(n, h->GetXaxis()->GetBinCenter(b), v);
    g->SetPointError(n, band ? 0.5 * h->GetXaxis()->GetBinWidth(b) : 0.0, e);
  }
  return g;
}

void StyleFrame(TH1 *f, double scale) {
  for (TAxis *a : {f->GetXaxis(), f->GetYaxis()}) {
    a->SetTitleSize(0.05 * scale);
    a->SetLabelSize(0.045 * scale);
    a->SetTitleFont(42);
    a->SetLabelFont(42);
  }
  f->GetYaxis()->SetTitleOffset(1.6 / scale);
  f->GetXaxis()->SetTitleOffset(1.05);
}

// draw one set of series into the current pad: the frame, the graphs, a reference line
void DrawSeries(std::vector<TH1 *> &hs, std::vector<std::string> &names, const Opts &o, bool bottom,
                double scale, TLegend *leg, bool hideX) {
  if (hs.empty()) return;
  const bool labels = Has(o, "labels");
  const bool logy = bottom ? Has(o, "rlog") : Has(o, "logy");
  const std::string style = bottom ? (Has(o, "rstyle") ? o.at("rstyle") : "points")
                                   : (Has(o, "style") ? o.at("style") : "points");
  // y range from what is drawn
  double lo = 1e300, hi = -1e300;
  double xmin = Num(o, "xmin", hs[0]->GetXaxis()->GetXmin());
  double xmax = Num(o, "xmax", hs[0]->GetXaxis()->GetXmax());
  std::vector<TGraphErrors *> gs;
  std::vector<std::vector<int>> gbins(hs.size());
  for (size_t ih = 0; ih < hs.size(); ++ih) {
    auto *g = ToGraph(hs[ih], style == "band", labels && !bottom, &gbins[ih]);
    if (labels && hs.size() > 1)                              // side by side within a category
      for (int i = 0; i < g->GetN(); ++i)
        g->GetX()[i] += (ih - 0.5 * (hs.size() - 1)) * 0.6 / hs.size();
    gs.push_back(g);
    for (int i = 0; i < g->GetN(); ++i) {
      double x = g->GetX()[i];
      if (!labels && (x < xmin || x > xmax)) continue;
      double y = g->GetY()[i], e = g->GetEY()[i];
      if (logy && y - e <= 0) { if (y > 0) { lo = std::min(lo, y); hi = std::max(hi, y + e); } continue; }
      lo = std::min(lo, y - e);
      hi = std::max(hi, y + e);
    }
  }
  if (lo > hi) { lo = 0; hi = 1; }
  double ymin, ymax;
  if (logy) { ymin = lo / 2; ymax = hi * 3; }
  else { double pad = 0.08 * (hi - lo + 1e-12); ymin = lo - pad; ymax = hi + pad; }
  ymin = Num(o, bottom ? "rmin" : "ymin", ymin);
  ymax = Num(o, bottom ? "rmax" : "ymax", ymax);

  auto *frame = (TH1 *)hs[0]->Clone(Form("frame_%s_%d", hs[0]->GetName(), bottom));
  frame->Reset();
  frame->SetDirectory(nullptr);
  frame->SetStats(false);
  frame->SetTitle("");
  frame->GetYaxis()->SetTitle(hs[0]->GetYaxis()->GetTitle());
  if (!labels) frame->GetXaxis()->SetRangeUser(xmin, xmax);
  frame->SetMinimum(ymin);
  frame->SetMaximum(ymax);
  StyleFrame(frame, scale);
  frame->GetYaxis()->SetNdivisions(bottom ? 505 : 510);
  if (labels) {
    frame->GetXaxis()->SetLabelSize(0.055 * scale);
    frame->GetXaxis()->LabelsOption("v");
  }
  if (hideX) { frame->GetXaxis()->SetLabelSize(0); frame->GetXaxis()->SetTitleSize(0); }
  gPad->SetLogy(logy);
  if (logy) frame->GetYaxis()->SetMoreLogLabels();
  frame->Draw("AXIS");
  if (!bottom && TString(hs[0]->GetTitle()).Length()) {          // the panel's title
    TLatex tl;
    tl.SetNDC();
    tl.SetTextFont(42);
    tl.SetTextSize(0.055);
    tl.SetTextAlign(11);
    tl.DrawLatex(gPad->GetLeftMargin(), 1 - gPad->GetTopMargin() + 0.02, hs[0]->GetTitle());
  }
  double yline = Num(o, bottom ? "rline" : "hline", 0);
  if (Has(o, bottom ? "rline" : "hline") && yline > ymin && yline < ymax) {
    double y = yline;
    double x0 = labels ? frame->GetXaxis()->GetXmin() : xmin, x1 = labels ? frame->GetXaxis()->GetXmax() : xmax;
    auto *l = new TLine(x0, y, x1, y);
    l->SetLineColor(TColor::GetColor("#9c9c9c"));
    l->Draw();
  }
  std::vector<std::string> bases;
  for (auto &n : names) { bool d; bases.push_back(BaseName(n, &d)); }
  for (size_t i = 0; i < hs.size(); ++i) {
    bool dashed;
    std::string base = BaseName(names[i], &dashed);
    int col = Colour(base, (int)i);
    auto *g = gs[i];
    g->SetLineColor(col);
    g->SetMarkerColor(col);
    g->SetLineWidth(2);
    g->SetMarkerStyle(20);
    g->SetMarkerSize(0.7);
    if (dashed) g->SetLineStyle(7);
    // lines and bands run over contiguous bins only: a masked bin breaks them
    std::vector<TGraphErrors *> segs;
    for (int k = 0; k < g->GetN();) {
      int l = k + 1;
      while (l < g->GetN() && gbins[i][l] == gbins[i][l - 1] + 1) ++l;
      auto *sg = new TGraphErrors(l - k, g->GetX() + k, g->GetY() + k, g->GetEX() + k, g->GetEY() + k);
      sg->SetLineColor(col); sg->SetLineWidth(2); sg->SetLineStyle(g->GetLineStyle());
      sg->SetFillColorAlpha(col, 0.25);
      segs.push_back(sg);
      k = l;
    }
    const bool ref = TString(base).BeginsWith("bulk") || base == "baseline_y0";   // a shape, no points
    if (style == "band") {
      for (auto *sg : segs) { sg->Draw("3 SAME"); sg->Draw("LX SAME"); }
      g->SetFillColorAlpha(col, 0.25);
    } else if (style == "line" || ref) {
      for (auto *sg : segs) sg->Draw("LX SAME");
    } else if (labels) {
      g->SetLineWidth(1);
      g->Draw("P SAME");
    } else {
      g->Draw("P SAME");
      for (auto *sg : segs) sg->Draw("LX SAME");
    }
    // a dashed twin of another series (e.g. the droplets of a setting) gets no legend entry
    bool twin = dashed && std::count(bases.begin(), bases.end(), base) > 1;
    if (leg && !bottom && !twin) {
      auto it = gLegend.find(base);
      leg->AddEntry(g, it != gLegend.end() ? it->second.c_str() : base.c_str(),
                    style == "band" || style == "line" ? "l" : "lp");
    }
  }
  gPad->RedrawAxis();
}

void DrawPanel(TDirectory *pd, TVirtualPad *pad) {
  Opts o = ParseOpts(ReadString(pd, "opts"));
  std::vector<std::string> tn, bn;
  auto top = Series(pd->GetDirectory("top"), &tn);
  auto bot = Series(pd->GetDirectory("bottom"), &bn);
  pad->cd();
  if (Has(o, "colz") && !top.empty()) {                     // a map
    auto *h = (TH2 *)top[0];
    double z = Num(o, "zsym", h->GetMaximum());
    h->SetStats(false);
    h->SetMinimum(-z);
    h->SetMaximum(z);
    h->SetContour(99);
    h->GetXaxis()->SetRangeUser(Num(o, "xmin", -1e9), Num(o, "xmax", 1e9));
    h->GetYaxis()->SetRangeUser(Num(o, "ymin", -1e9), Num(o, "ymax", 1e9));
    StyleFrame(h, 1.3);
    h->GetZaxis()->SetLabelSize(0.045);
    gPad->SetRightMargin(0.2);
    h->Draw("COLZ");
    return;
  }
  TPad *pt = nullptr, *pb = nullptr;
  if (!bot.empty()) {
    pt = new TPad(Form("%s_t", pd->GetName()), "", 0, 0.36, 1, 1);
    pb = new TPad(Form("%s_b", pd->GetName()), "", 0, 0, 1, 0.36);
    pt->SetBottomMargin(0.02);
    pt->SetTopMargin(0.1);
    pb->SetTopMargin(0.03);
    pb->SetBottomMargin(0.3);
    for (auto *p : {pt, pb}) { p->SetLeftMargin(0.2); p->SetRightMargin(0.03); p->Draw(); }
  } else {
    gPad->SetLeftMargin(0.2);
    gPad->SetRightMargin(0.03);
    gPad->SetTopMargin(0.1);
    gPad->SetBottomMargin(Has(o, "labels") ? 0.36 : 0.13);
  }
  if (pt) pt->cd();
  size_t nleg = top.size();
  double lx = Num(o, "legx", 0.6);
  TLegend *leg = nullptr;
  if (Has(o, "legend")) {
    if (o.count("legpos") && o.at("legpos") == "tl") leg = new TLegend(0.23, 0.88 - 0.045 * nleg, 0.6, 0.88);
    else leg = new TLegend(lx, 0.88 - 0.045 * nleg, 0.97, 0.88);
  }
  if (leg) { leg->SetBorderSize(0); leg->SetFillStyle(0); leg->SetTextSize(0.034); }
  DrawSeries(top, tn, o, false, 1.0, leg, pb != nullptr);
  if (leg) leg->Draw();
  if (pb) {
    pb->cd();
    DrawSeries(bot, bn, o, true, 1.6, nullptr, false);
  }
}

void DrawFigure(TDirectory *fd, const TString &outdir, const TString &formats, TFile *fout) {
  Opts fo = ParseOpts(ReadString(fd, "opts"));
  std::vector<TDirectory *> panels;
  TIter next(fd->GetListOfKeys());
  while (auto *k = (TKey *)next())
    if (TString(k->GetClassName()) == "TDirectory" || TString(k->GetClassName()) == "TDirectoryFile")
      panels.push_back(fd->GetDirectory(k->GetName()));
  std::sort(panels.begin(), panels.end(),
            [](TDirectory *a, TDirectory *b) { return TString(a->GetName()) < TString(b->GetName()); });
  int ncol = (int)Num(fo, "ncol", 3);
  int nrow = (panels.size() + ncol - 1) / ncol;
  auto *c = new TCanvas(fd->GetName(), ReadString(fd, "title"), (int)Num(fo, "w", 400 * ncol),
                        (int)Num(fo, "h", 400 * nrow) + 40);
  auto *head = new TPad("head", "", 0, 1 - 40.0 / c->GetWh(), 1, 1);
  auto *body = new TPad("body", "", 0, 0, 1, 1 - 40.0 / c->GetWh());
  head->Draw();
  body->Draw();
  head->cd();
  TLatex t;
  t.SetTextFont(42);
  t.SetTextSize(0.45);
  t.SetNDC();
  t.DrawLatex(0.005, 0.3, ReadString(fd, "title"));
  body->cd();
  body->Divide(ncol, nrow, 0.002, 0.002);
  for (size_t i = 0; i < panels.size(); ++i) DrawPanel(panels[i], body->cd(i + 1));
  c->cd();
  fout->cd();
  c->Write();
  TObjArray *fmt = formats.Tokenize(",");
  for (int i = 0; i < fmt->GetEntries(); ++i)
    c->SaveAs(Form("%s/%s.%s", outdir.Data(), fd->GetName(),
                   ((TObjString *)fmt->At(i))->GetString().Data()));
  delete fmt;
}

void Style() {
  gStyle->SetOptStat(0);
  gStyle->SetOptTitle(1);
  gStyle->SetTitleFont(42, "");
  gStyle->SetTitleSize(0.055, "");
  gStyle->SetTitleBorderSize(0);
  gStyle->SetTitleFillColor(0);
  gStyle->SetTitleX(0.17);
  gStyle->SetTitleAlign(13);
  gStyle->SetPadTickX(1);
  gStyle->SetPadTickY(1);
  gStyle->SetLegendFont(42);
  gStyle->SetEndErrorSize(0);
  // diverging palette for the maps: blue - white - red
  double stops[3] = {0, 0.5, 1}, r[3] = {0.13, 1, 0.70}, g[3] = {0.40, 1, 0.09}, b[3] = {0.67, 1, 0.17};
  TColor::CreateGradientColorTable(3, stops, r, g, b, 99);
  gStyle->SetNumberContours(99);
}

}  // namespace lsplot

void plot_scan_hists(const char *input = "liquefier_scan_hists.root", const char *outdir = "",
                     const char *only = "", const char *formats = "png") {
  using namespace lsplot;
  gROOT->SetBatch(true);
  Style();
  TFile in(input);
  if (in.IsZombie()) { printf("cannot open %s\n", input); return; }
  TString od = outdir && *outdir ? TString(outdir) : TString(gSystem->GetDirName(input));
  gSystem->mkdir(od, true);
  TObjArray *leg = ReadString(&in, "legend").Tokenize("|");
  for (int i = 0; i < leg->GetEntries(); ++i) {
    TString e = ((TObjString *)leg->At(i))->GetString();
    int eq = e.Index("=");
    gLegend[TString(e(0, eq)).Data()] = TString(e(eq + 1, e.Length())).Data();
  }
  delete leg;
  TString sel = TString(",") + only + ",";
  TFile out(od + "/liquefier_scan_canvases.root", "RECREATE");
  TIter next(in.GetListOfKeys());
  int n = 0;
  while (auto *k = (TKey *)next()) {
    TString name = k->GetName();
    if (!name.BeginsWith("fig")) continue;
    if (TString(only).Length() && !sel.Contains("," + name + ",")) continue;
    DrawFigure(in.GetDirectory(name), od, formats, &out);
    ++n;
  }
  out.Close();
  printf("%d figures -> %s/liquefier_scan_canvases.root and %s/<fig>.{%s}\n", n, od.Data(), od.Data(),
         formats);
}
