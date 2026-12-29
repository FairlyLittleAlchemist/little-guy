// The guitar from a Windows recording device, 44.1 kHz. Of two channels the louder one is the guitar. Reopens by itself.
#pragma once
#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <functiondiscoverykeys_devpkey.h> // needs mmdeviceapi.h first
#include <wrl/client.h>
#include <atomic>
#include <cmath>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class Capture {
public:
    using Sink = std::function<void(const float*, size_t)>;
    struct Device { std::wstring id, name; };
    Capture(Sink sink, std::function<void()> changed) : sink_(std::move(sink)), changed_(std::move(changed)) { // changed: the sound now comes from somewhere else, or stopped
        thread_ = std::thread([this] { run(); }); }
    ~Capture() { stop_ = true; thread_.join(); }
    void choose(const std::wstring& id) { std::lock_guard<std::mutex> l(mutex_); id_ = id; again_ = true; name_ = L"Opening"; trouble_.clear(); } // empty: Windows' default
    std::wstring name() { std::lock_guard<std::mutex> l(mutex_); return name_; }
    std::wstring trouble() { std::lock_guard<std::mutex> l(mutex_); return trouble_; }
    static std::vector<Device> list() {
        std::vector<Device> out; Com com; Ptr<IMMDeviceEnumerator> e; Ptr<IMMDeviceCollection> c; UINT n = 0;
        if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&e))) || FAILED(e->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &c))) return out;
        c->GetCount(&n);
        for (UINT i = 0; i < n; ++i) { Ptr<IMMDevice> d; LPWSTR id = nullptr; if (FAILED(c->Item(i, &d)) || FAILED(d->GetId(&id))) continue; out.push_back({id, title(d.Get())}); CoTaskMemFree(id); }
        return out;
    }

private:
    template <class T> using Ptr = Microsoft::WRL::ComPtr<T>;
    struct Com { HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED); ~Com() { if (SUCCEEDED(hr)) CoUninitialize(); } };
    static std::wstring title(IMMDevice* d) {
        Ptr<IPropertyStore> p; PROPVARIANT v; PropVariantInit(&v); std::wstring s = L"guitar input";
        if (SUCCEEDED(d->OpenPropertyStore(STGM_READ, &p)) && SUCCEEDED(p->GetValue(PKEY_Device_FriendlyName, &v)) && v.vt == VT_LPWSTR) s = v.pwszVal;
        PropVariantClear(&v); return s;
    }
    void say(const std::wstring& name, const std::wstring& trouble) { std::lock_guard<std::mutex> l(mutex_); name_ = name; trouble_ = trouble; }
    void run() {
        Com com;
        while (!stop_) {
            changed_(); const HRESULT hr = listen();
            if (stop_) break;
            if (FAILED(hr) && !again_) say(L"", hr == E_ACCESSDENIED ? L"Windows blocks the microphone. Allow desktop apps in Settings, Privacy, Microphone." : hr == E_NOTFOUND ? L"No recording device found. Plug in your guitar interface." : hr == AUDCLNT_E_DEVICE_IN_USE ? L"Another program is using this input on its own." : L"This input did not open. Click its name to pick another.");
            for (int i = 0; i < 20 && !stop_ && !again_; ++i) Sleep(50);
        }
    }
    HRESULT listen() {
        std::wstring id; { std::lock_guard<std::mutex> l(mutex_); id = id_; again_ = false; }
        Ptr<IMMDeviceEnumerator> e; Ptr<IMMDevice> d; Ptr<IAudioClient> c; Ptr<IAudioCaptureClient> r; HRESULT hr;
        if (FAILED(hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&e)))) return hr;
        if (FAILED(hr = id.empty() ? e->GetDefaultAudioEndpoint(eCapture, eConsole, &d) : e->GetDevice(id.c_str(), &d))) return hr;
        if (FAILED(hr = d->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, &c))) return hr;
        WAVEFORMATEX f{WAVE_FORMAT_IEEE_FLOAT, 2, 44100, 44100 * 8, 8, 32, 0};
        if (FAILED(hr = c->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, 200000, 0, &f, nullptr))) return hr;
        struct Event { HANDLE h = CreateEventW(nullptr, FALSE, FALSE, nullptr); ~Event() { CloseHandle(h); } } event;
        if (FAILED(hr = c->SetEventHandle(event.h)) || FAILED(hr = c->GetService(IID_PPV_ARGS(&r))) || FAILED(hr = c->Start())) return hr;
        if (!again_) say(title(d.Get()), L"");
        float loudest[2] = {}; int k = 0; std::vector<float> mono;
        while (!stop_ && !again_) {
            WaitForSingleObject(event.h, 200);
            for (UINT32 n = 0; SUCCEEDED(hr = r->GetNextPacketSize(&n)) && n;) {
                BYTE* p; DWORD flags;
                if (FAILED(hr = r->GetBuffer(&p, &n, &flags, nullptr, nullptr))) break;
                const float* x = reinterpret_cast<const float*>(p); mono.assign(n, 0.0f);
                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT)) {
                    float top[2] = {}; for (UINT32 i = 0; i < 2 * n; ++i) top[i % 2] = std::max(top[i % 2], std::fabs(x[i]));
                    for (int c = 0; c < 2; ++c) loudest[c] = std::max(loudest[c] * 0.998f, top[c]);
                    if (loudest[1 - k] > 2 * loudest[k]) k = 1 - k; for (UINT32 i = 0; i < n; ++i) mono[i] = x[2 * i + k];
                }
                r->ReleaseBuffer(n); sink_(mono.data(), n);
            }
            if (FAILED(hr)) return hr; // unplugged
        }
        c->Stop(); return S_OK;
    }
    Sink sink_; std::function<void()> changed_; std::thread thread_; std::mutex mutex_; std::wstring id_, name_, trouble_; std::atomic<bool> stop_{false}, again_{false};
};
