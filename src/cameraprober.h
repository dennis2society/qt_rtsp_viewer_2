#pragma once

#include "mediainfo.h"
#include "onvifclient.h"
#include "rtspdescriber.h"

#include <QHash>
#include <QList>
#include <QObject>
#include <QPointer>
#include <QStringList>

class StreamProbe;

/// One stream offered by a camera.
struct DiscoveredStream {
    QString pathAndQuery; // also the key within a camera
    quint16 port = 554;
    QString name; // ONVIF profile name, or the path
    VideoFormat format;
    QString audioCodec;
    int govLength = 0;
    QStringList sources; // where the details came from: ONVIF, SDP, FFmpeg
    int rtspCode = 0; // last DESCRIBE status
    QString note; // problems worth showing (failed DESCRIBE, rejected login, ...)
    QString onvifCodec; // what ONVIF claimed, when SDP showed a different codec
    QString aliasOf; // name of an earlier stream with identical parameter sets
    QByteArray parameterSets;
    bool working = false; // DESCRIBE returned 200
};

/// Finds every stream of one camera and its format, cheapest source first:
///   1. ONVIF GetProfiles + GetStreamUri (exact URLs, resolution, FPS, bitrate)
///   2. RTSP DESCRIBE of each URL; the SDP gives the real codec and the SPS
///      the real resolution (ONVIF v1 reports H.265 streams as "H264")
///   3. Without ONVIF: DESCRIBE of known vendor path families, stopping at the
///      first family that works, so a camera is not hammered with every path
///   4. Optional deep probe (FFmpeg) for whatever is still unknown (often FPS)
/// Stops as soon as credentials are rejected to avoid camera lock-outs.
class CameraProber : public QObject
{
    Q_OBJECT

public:
    enum class State {
        Probing,
        Done,
        AuthRequired,
        AuthFailed,
        NoStreams,
    };
    Q_ENUM(State)

    struct Options {
        QString host;
        quint16 rtspPort = 554;
        QString user;
        QString pass;
        QString preferredPath; // tried first when guessing
        QStringList knownPaths; // e.g. from URL history, same host first
        QStringList onvifXAddrs; // from WS-Discovery
        QList<quint16> onvifPorts; // tried when no XAddr is known
        QString vendorHint; // RTSP Server header, ONVIF hardware name, ...
        int timeoutMs = 2000;
        bool deepProbe = true;
    };

    explicit CameraProber(const Options &opts, QObject *parent = nullptr);
    ~CameraProber() override;

    void start();
    State state() const
    {
        return m_state;
    }
    QString statusText() const
    {
        return m_statusText;
    }
    bool onvifFound() const
    {
        return m_onvifOk;
    }
    QString server() const
    {
        return m_server;
    }
    QStringList triedLog() const
    {
        return m_tried;
    }
    const Options &options() const
    {
        return m_opts;
    }

    /// Full URL including credentials (for opening / copying).
    QString urlFor(const DiscoveredStream &s) const;
    /// Same URL with the password masked (for display).
    QString displayUrlFor(const DiscoveredStream &s) const;

signals:
    void streamUpdated(const DiscoveredStream &stream);
    void stateChanged(CameraProber::State state, const QString &text);
    void finished();

private:
    // ONVIF phase
    void tryNextOnvifEndpoint();
    void onOnvifCapabilities(const OnvifCapabilities &caps);
    void onOnvifProfiles(const QList<OnvifProfile> &profiles);
    void requestNextStreamUri();
    void onOnvifStreamUri(const QString &token, const QString &uri);
    void onOnvifFailed(const QString &error);

    // RTSP phase
    void startRtspPhase();
    void describeNext();
    void onDescribed(const RtspDescriber::Result &r);
    RtspDescriber *describerFor(quint16 port);

    // Deep probe phase
    void startDeepPhase();
    void probeNext();

    void finish();
    void setState(State s, const QString &text);
    DiscoveredStream &streamFor(const QString &pathAndQuery, quint16 port);
    QString hostForUrls() const;

    Options m_opts;
    State m_state = State::Probing;
    QString m_statusText;
    QString m_server;
    QStringList m_tried;

    // ONVIF
    OnvifClient *m_onvif = nullptr;
    enum class OnvifStep {
        Capabilities,
        Profiles,
        StreamUri,
        Done
    } m_onvifStep = OnvifStep::Done;
    QStringList m_onvifEndpoints; // device service URLs to try
    int m_nextEndpoint = 0;
    QString m_mediaXAddr;
    QList<OnvifProfile> m_profiles;
    int m_nextProfile = 0;
    bool m_onvifOk = false;
    QString m_onvifError;

    // RTSP
    QHash<quint16, RtspDescriber *> m_describers;
    struct Candidate {
        QString path;
        quint16 port = 554;
        int family = 0; // >= 0: index into the guess families; < 0: see kKnownStream / kCanary
    };
    QList<Candidate> m_candidates;
    int m_nextCandidate = 0;
    int m_lockedFamily = -1; // first family with a working path
    bool m_catchAll = false; // camera answered a random path with 200
    QByteArray m_catchAllFingerprint;
    DiscoveredStream m_catchAllStream; // first guessed path that matched the catch-all answer
    bool m_rtspStopped = false;

    // Deep probe
    QList<QString> m_probeQueue;
    QPointer<StreamProbe> m_probe;

    QList<DiscoveredStream> m_streams; // in display order
};
