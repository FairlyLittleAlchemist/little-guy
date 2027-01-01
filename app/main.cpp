// Little guy, the app: hears your guitar and says which chord it thinks that is. All in one file, nothing to install.
#include <windows.h>
#include <windowsx.h>
#include <d2d1.h>
#include <dwmapi.h>
#include <dwrite.h>
#include <shellapi.h>
#include "capture.h"
#include "chords.h"
#include "fingers.h"
#include "ears.h"
#pragma comment(lib, "d2d1")
#pragma comment(lib, "dwrite")
#pragma comment(lib, "dwmapi")
#pragma comment(lib, "ole32")
#pragma comment(lib, "user32")
#pragma comment(lib, "gdi32")
#pragma comment(lib, "shell32")
using Microsoft::WRL::ComPtr;

namespace {
constexpr float kW = 340, kH = 500;
struct Color { static D2D1_COLOR_F of(unsigned rgb, float a = 1) { return D2D1::ColorF(rgb, a); } };
constexpr unsigned kBack = 0x202020, kInk = 0xEDEDED, kSoft = 0x9A9A9A, kLine = 0x6A6A6A, kDot = 0xEDEDED, kMeter = 0x7FA87F, kBad = 0xE07B6A;

class Window {
public:
    bool open(HINSTANCE app, bool shown) {
        D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, factory_.GetAddressOf()); DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), reinterpret_cast<IUnknown**>(write_.GetAddressOf()));
        WNDCLASSEXW c{sizeof c}; c.style = CS_HREDRAW | CS_VREDRAW; c.lpfnWndProc = message; c.hInstance = app; c.hCursor = LoadCursorW(nullptr, IDC_ARROW); c.hIcon = c.hIconSm = LoadIconW(app, MAKEINTRESOURCEW(1)); c.lpszClassName = L"LittleGuy"; RegisterClassExW(&c);
        const UINT dpi = GetDpiForSystem(); RECT r{0, 0, MulDiv(int(kW), dpi, 96), MulDiv(int(kH), dpi, 96)}; const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX; AdjustWindowRectExForDpi(&r, style, FALSE, 0, dpi);
        window_ = CreateWindowExW(0, c.lpszClassName, L"Little guy", style, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr, app, this); if (!window_) return false;
        const BOOL dark = TRUE; DwmSetWindowAttribute(window_, 20, &dark, sizeof dark); const COLORREF bar = RGB(0x20, 0x20, 0x20); DwmSetWindowAttribute(window_, 35, &bar, sizeof bar);
        ShowWindow(window_, shown ? SW_SHOW : SW_HIDE); SetTimer(window_, 1, 33, nullptr); return true;
    }
    void listen() { capture_ = std::make_unique<Capture>([this](const float* x, size_t n) { ears_.hear(x, n); }, [this] { ears_.forget(); }); }
    // For checking the window without a guitar: show these notes and save a picture.
    void pretend(std::vector<int> notes) { fake_ = std::move(notes); faked_ = true; }
    HWND handle() const { return window_; }

private:
    static LRESULT CALLBACK message(HWND w, UINT m, WPARAM a, LPARAM b) {
        if (m == WM_NCCREATE) SetWindowLongPtrW(w, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(b)->lpCreateParams));
        auto* me = reinterpret_cast<Window*>(GetWindowLongPtrW(w, GWLP_USERDATA)); return me ? me->on(w, m, a, b) : DefWindowProcW(w, m, a, b);
    }
    LRESULT on(HWND w, UINT m, WPARAM a, LPARAM b) {
        switch (m) {
        case WM_TIMER: tick(); return 0;
        case WM_ERASEBKGND: return 1;
        case WM_PAINT: { PAINTSTRUCT p; window_ = w; BeginPaint(w, &p); paint(); EndPaint(w, &p); return 0; }
        case WM_SIZE: target_.Reset(); return 0;
        case WM_DPICHANGED: { const RECT* r = reinterpret_cast<RECT*>(b); SetWindowPos(w, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE); target_.Reset(); return 0; }
        case WM_MOUSEMOVE: { const int h = hit(b); if (h != hover_) { hover_ = h; InvalidateRect(w, nullptr, FALSE); } return 0; }
        case WM_SETCURSOR: if (LOWORD(b) == HTCLIENT) { SetCursor(LoadCursorW(nullptr, hover_ ? IDC_HAND : IDC_ARROW)); return TRUE; } break;
        case WM_LBUTTONUP: if (hit(b)) devices(); return 0;
        case WM_KEYDOWN: if (a == VK_RETURN || a == VK_SPACE) devices(); return 0;
        case WM_DESTROY: PostQuitMessage(0); return 0;
        }
        return DefWindowProcW(w, m, a, b);
    }
    static D2D1_RECT_F input() { return D2D1::RectF(20, kH - 46, kW - 20, kH - 14); }
    int hit(LPARAM p) const {
        const float s = 96.0f / GetDpiForWindow(window_), x = GET_X_LPARAM(p) * s, y = GET_Y_LPARAM(p) * s; const auto r = input();
        return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
    }
    void devices() {
        const auto list = Capture::list(); HMENU m = CreatePopupMenu(); AppendMenuW(m, MF_STRING, 1, L"Default input");
        for (size_t i = 0; i < list.size(); ++i) AppendMenuW(m, MF_STRING, i + 2, list[i].name.c_str());
        POINT p; GetCursorPos(&p); const int k = TrackPopupMenu(m, TPM_RETURNCMD | TPM_BOTTOMALIGN, p.x, p.y, 0, window_, nullptr); DestroyMenu(m);
        if (k && capture_) { capture_->choose(k == 1 ? L"" : list[k - 2].id); ears_.forget(); shown_.clear(); last_.clear(); ringing_ = false; silent_ = true; hand_.forget(); }
    }
    void tick() {
        const auto n = faked_ ? fake_ : ears_.notes(); const ULONGLONG t = GetTickCount64();
        if (n != last_) { last_ = n; changed_ = t; }
        if (n.empty()) { ringing_ = false; silent_ = true; }
        else { ringing_ = true; if (t - changed_ >= 50 || shown_.empty()) if (n != shown_) { shown_ = n; name_ = chords::name(n); shape_ = hand_.next(n, t / 1000.0, !silent_); silent_ = false; } heard_ = t; } // steady for a moment, so that a strum does not flicker
        if (!ringing_ && t - heard_ > 4000) shown_.clear();
        InvalidateRect(window_, nullptr, FALSE);
    }

    ComPtr<ID2D1SolidColorBrush> ink(unsigned c, float a = 1) { ComPtr<ID2D1SolidColorBrush> b; target_->CreateSolidColorBrush(Color::of(c, a), &b); return b; }
    void text(const std::wstring& s, D2D1_RECT_F r, float size, unsigned c, bool bold = false, bool middle = true, float a = 1, bool fit = false) {
        ComPtr<IDWriteTextLayout> l;
        for (;; size *= 0.92f) {
            ComPtr<IDWriteTextFormat> f; write_->CreateTextFormat(L"Segoe UI", nullptr, bold ? DWRITE_FONT_WEIGHT_BOLD : DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, size, L"en-us", &f);
            f->SetTextAlignment(middle ? DWRITE_TEXT_ALIGNMENT_CENTER : DWRITE_TEXT_ALIGNMENT_LEADING); f->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER); if (fit) f->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
            l.Reset(); write_->CreateTextLayout(s.c_str(), UINT32(s.size()), f.Get(), r.right - r.left, r.bottom - r.top, &l); DWRITE_TEXT_METRICS m; l->GetMetrics(&m);
            if (!fit || m.widthIncludingTrailingWhitespace <= r.right - r.left) break;
            if (size < 11) { ComPtr<IDWriteInlineObject> dots; write_->CreateEllipsisTrimmingSign(f.Get(), &dots); const DWRITE_TRIMMING cut{DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0}; l->SetTrimming(&cut, dots.Get()); break; } // small enough, now cut
        }
        target_->DrawTextLayout(D2D1::Point2F(r.left, r.top), l.Get(), ink(c, a).Get(), D2D1_DRAW_TEXT_OPTIONS_CLIP);
    }
    void box(D2D1_RECT_F r, float round, unsigned c, float a = 1) { target_->FillRoundedRectangle(D2D1::RoundedRect(r, round, round), ink(c, a).Get()); }
    void dot(float x, float y, float rx, float ry, unsigned c, float a = 1) { target_->FillEllipse(D2D1::Ellipse(D2D1::Point2F(x, y), rx, ry), ink(c, a).Get()); }
    void line(float x, float y, float u, float v, float w, unsigned c, float a = 1) { target_->DrawLine(D2D1::Point2F(x, y), D2D1::Point2F(u, v), ink(c, a).Get(), w); }

    void diagram(float x, float y, float w, float h, float a) { // the chord box: low E on the left, the nut on top
        int lo = 99, hi = 0; for (int f : shape_.fret) if (f > 0) { lo = std::min(lo, f); hi = std::max(hi, f); }
        const int first = hi <= 5 ? 1 : lo, rows = std::max(5, hi - first + 1); const float dx = w / 5, dy = h / rows;
        for (int i = 0; i < 6; ++i) line(x + i * dx, y, x + i * dx, y + h, 1, kLine, a);
        for (int i = 0; i <= rows; ++i) line(x, y + i * dy, x + w, y + i * dy, 1, kLine, a);
        if (first == 1) line(x - 1, y, x + w + 1, y, 4, kInk, a); else text(std::to_wstring(first), D2D1::RectF(x - 44, y, x - 16, y + dy), 16, kSoft, false, true, a);
        if (!shape_.found) return;
        for (int k = 0; k < 6; ++k) {
            const float at = x + k * dx; const int f = shape_.fret[k];
            if (f > 0) dot(at, y + (f - first + 0.5f) * dy, 10, 10, kDot, a); else text(f ? L"\u00D7" : L"\u25CB", D2D1::RectF(at - 14, y - 30, at + 14, y - 6), 16, f ? kLine : kDot, false, true, a);
        }
    }
    void paint() {
        RECT c; GetClientRect(window_, &c); const float dpi = float(GetDpiForWindow(window_));
        if (!target_) { factory_->CreateHwndRenderTarget(D2D1::RenderTargetProperties(D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1::PixelFormat(), dpi, dpi), D2D1::HwndRenderTargetProperties(window_, D2D1::SizeU(c.right, c.bottom)), &target_); if (!target_) return; }
        target_->BeginDraw(); target_->Clear(Color::of(kBack));
        const bool any = !shown_.empty(); const float a = !any ? 0.4f : ringing_ ? 1.0f : 0.5f;
        text(any ? name_.title : L"\u2013", D2D1::RectF(20, 18, kW - 20, 90), 48, kInk, true, true, a, true);
        text(any ? name_.words : L"", D2D1::RectF(20, 94, kW - 20, 118), 14, kSoft, false, true, a, true);
        diagram(75, 164, kW - 150, 210, a);
        std::wstring names; for (int n : shown_) names += (names.empty() ? L"" : L"   ") + chords::note(n);
        text(any && !shape_.found && shown_.size() > 1 ? names + L"   (no fingering)" : names, D2D1::RectF(20, 388, kW - 20, 414), 15, kInk, false, true, a, true);

        const std::wstring trouble = capture_ ? capture_->trouble() : L""; const float level = std::max(0.0f, std::min(1.0f, (ears_.level() + 70) / 70)); // -70 to 0 dB
        line(20, kH - 56, kW - 20, kH - 56, 2, 0x383838); if (level > 0.01f) line(20, kH - 56, 20 + (kW - 40) * level, kH - 56, 2, ears_.level() > -1 ? kBad : kMeter);
        text(!trouble.empty() ? trouble : (capture_ ? capture_->name() : L"R\u00E9seau de microphones (a long name, to see that it fits in the window)"), D2D1::RectF(input().left, input().top, input().right - 16, input().bottom), 12, !trouble.empty() ? kBad : hover_ ? kInk : kSoft, false, true, 1, true);
        text(L"\u25BE", D2D1::RectF(input().right - 16, input().top, input().right, input().bottom), 12, hover_ ? kInk : kSoft);
        if (target_->EndDraw() == D2DERR_RECREATE_TARGET) target_.Reset();
    }

    HWND window_ = nullptr; ComPtr<ID2D1Factory> factory_; ComPtr<IDWriteFactory> write_; ComPtr<ID2D1HwndRenderTarget> target_;
    Ears ears_; std::unique_ptr<Capture> capture_; std::vector<int> last_, shown_, fake_; bool faked_ = false, ringing_ = false; int hover_ = 0; ULONGLONG changed_ = 0, heard_ = 0;
    chords::Name name_; fingers::Hand hand_; fingers::Shape shape_; bool silent_ = true;
};
}

int WINAPI wWinMain(HINSTANCE app, HINSTANCE, PWSTR, int) {
    int n = 0; wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n); const std::wstring what = n > 1 ? a[1] : L"";
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    Window w; if (!w.open(app, true)) return 1;
    if (what == L"--pretend") { std::vector<int> notes; for (int i = 2; i < n; ++i) notes.push_back(_wtoi(a[i])); w.pretend(notes); } else w.listen();
    MSG m; while (GetMessageW(&m, nullptr, 0, 0) > 0) { TranslateMessage(&m); DispatchMessageW(&m); }
    return 0;
}
