#include "cameraprober.h"
#include "streamprobe.h"

#include <QRandomGenerator>
#include <QRegularExpression>
#include <QSet>
#include <QUrl>

namespace
{
/// Stream path families of common camera firmwares. Paths of one family are
/// the main/sub/third stream of the same camera; once one path of a family
/// works, other families are not tried any more.
struct PathFamily {
    const char *vendorPattern = ""; // matched against Server header / ONVIF hardware, may be empty
    QStringList paths;
};

const QList<PathFamily> &pathFamilies()
{
    static const QList<PathFamily> families = {
        {"tp-?link|tapo|vigi", {QStringLiteral("/stream1"), QStringLiteral("/stream2")}},
        {"hikvision|hikv", {QStringLiteral("/Streaming/Channels/101"), QStringLiteral("/Streaming/Channels/102"), QStringLiteral("/Streaming/Channels/103")}},
        {"dahua|amcrest|lorex",
         {QStringLiteral("/cam/realmonitor?channel=1&subtype=0"),
          QStringLiteral("/cam/realmonitor?channel=1&subtype=1"),
          QStringLiteral("/cam/realmonitor?channel=1&subtype=2")}},
        {"reolink", {QStringLiteral("/h264Preview_01_main"), QStringLiteral("/h264Preview_01_sub")}},
        {"reolink", {QStringLiteral("/Preview_01_main"), QStringLiteral("/Preview_01_sub")}},
        {"foscam", {QStringLiteral("/videoMain"), QStringLiteral("/videoSub")}},
        {"axis", {QStringLiteral("/axis-media/media.amp")}},
        {"uniview|unv", {QStringLiteral("/unicast/c1/s0/live"), QStringLiteral("/unicast/c1/s1/live")}},
        {"", {QStringLiteral("/live/main"), QStringLiteral("/live/sub")}},
        {"", {QStringLiteral("/live/ch00_0"), QStringLiteral("/live/ch00_1")}},
        {"", {QStringLiteral("/live/0/MAIN"), QStringLiteral("/live/0/SUB")}},
        {"", {QStringLiteral("/11"), QStringLiteral("/12")}},
        {"", {QStringLiteral("/onvif1"), QStringLiteral("/onvif2")}},
        {"", {QStringLiteral("/av0_0"), QStringLiteral("/av0_1")}},
        {"", {QStringLiteral("/ch0_0.h264"), QStringLiteral("/ch0_1.h264")}},
        {"", {QStringLiteral("/")}},
        {"", {QStringLiteral("/live")}},
        {"", {QStringLiteral("/live.sdp")}},
        {"", {QStringLiteral("/stream")}},
        {"", {QStringLiteral("/h264")}},
        {"", {QStringLiteral("/h264_stream")}},
        {"", {QStringLiteral("/0")}},
        {"", {QStringLiteral("/1")}},
        {"", {QStringLiteral("/media/video1")}},
        {"", {QStringLiteral("/video1")}},
        {"", {QStringLiteral("/mpeg4")}},
        {"axis", {QStringLiteral("/mpeg4/media.amp")}},
        {"", {QStringLiteral("/MediaInput/h264")}},
    };
    return families;
}

QString normalisePath(QString p)
{
    p = p.trimmed();
    if (!p.startsWith(QLatin1Char('/')))
        p.prepend(QLatin1Char('/'));
    return p;
}

QString pathOf(const QUrl &u)
{
    QString p = u.path();
    if (p.isEmpty())
        p = QStringLiteral("/");
    if (u.hasQuery())
        p += QLatin1Char('?') + u.query(QUrl::FullyEncoded);
    return p;
}

constexpr int kKnownStream = -1; // URL from ONVIF, only confirmed
constexpr int kCanary = -2; // random path: does the camera answer any path?

/// Identifies "the same encoder output" across paths.
QByteArray fingerprintOf(const SdpInfo &sdp)
{
    return sdp.video.codec.toLatin1() + '|' + QByteArray::number(sdp.video.width) + 'x' + QByteArray::number(sdp.video.height) + '|' + sdp.parameterSets;
}

bool looksLikeAuthError(const QString &err)
{
    static const QRegularExpression re(QStringLiteral("not ?auth|unauthori|HTTP 40[01]|password|credential"), QRegularExpression::CaseInsensitiveOption);
    return re.match(err).hasMatch();
}
} // namespace

// -----------------------------------------------------------------------------
CameraProber::CameraProber(const Options &opts, QObject *parent)
    : QObject(parent)
    , m_opts(opts)
{
}

CameraProber::~CameraProber()
{
    // Children (describers, ONVIF client, probe) are destroyed with us; make sure
    // none of them calls back into a half-destroyed object.
    for (RtspDescriber *d : std::as_const(m_describers))
        d->disconnect(this);
    if (m_onvif)
        m_onvif->disconnect(this);
    if (m_probe)
        m_probe->disconnect(this);
}

void CameraProber::setState(State s, const QString &text)
{
    m_state = s;
    m_statusText = text;
    emit stateChanged(s, text);
}

QString CameraProber::hostForUrls() const
{
    return m_opts.host;
}

QString CameraProber::urlFor(const DiscoveredStream &s) const
{
    QUrl u(QString::fromLatin1(RtspDescriber::buildUri(hostForUrls(), s.port, s.pathAndQuery)));
    if (!m_opts.user.isEmpty()) {
        u.setUserName(m_opts.user);
        if (!m_opts.pass.isEmpty())
            u.setPassword(m_opts.pass);
    }
    return u.toString();
}

QString CameraProber::displayUrlFor(const DiscoveredStream &s) const
{
    QUrl u(QString::fromLatin1(RtspDescriber::buildUri(hostForUrls(), s.port, s.pathAndQuery)));
    if (m_opts.user.isEmpty())
        return u.toString();
    u.setUserName(m_opts.user);
    QString text = u.toString();
    if (!m_opts.pass.isEmpty()) {
        const int at = text.indexOf(QLatin1Char('@'));
        if (at > 0)
            text.insert(at, QStringLiteral(":•••"));
    }
    return text;
}

DiscoveredStream &CameraProber::streamFor(const QString &pathAndQuery, quint16 port)
{
    for (DiscoveredStream &s : m_streams)
        if (s.pathAndQuery == pathAndQuery && s.port == port)
            return s;
    DiscoveredStream s;
    s.pathAndQuery = pathAndQuery;
    s.port = port;
    s.name = pathAndQuery;
    m_streams.append(s);
    return m_streams.last();
}

// -----------------------------------------------------------------------------
// ONVIF
// -----------------------------------------------------------------------------
void CameraProber::start()
{
    // Device-service endpoints: WS-Discovery XAddrs first, then the configured ports.
    QSet<quint16> ports;
    for (const QString &x : std::as_const(m_opts.onvifXAddrs)) {
        const QUrl u(x);
        const quint16 port = static_cast<quint16>(u.port(80));
        if (u.isValid() && !ports.contains(port)) {
            ports.insert(port);
            m_onvifEndpoints.append(QString::number(port));
        }
    }
    for (quint16 port : std::as_const(m_opts.onvifPorts)) {
        if (!ports.contains(port)) {
            ports.insert(port);
            m_onvifEndpoints.append(QString::number(port));
        }
    }

    if (m_onvifEndpoints.isEmpty()) {
        startRtspPhase();
        return;
    }

    m_onvif = new OnvifClient(this);
    m_onvif->setTimeout(qMax(3000, m_opts.timeoutMs * 2));
    connect(m_onvif, &OnvifClient::capabilitiesReady, this, &CameraProber::onOnvifCapabilities);
    connect(m_onvif, &OnvifClient::profilesReady, this, &CameraProber::onOnvifProfiles);
    connect(m_onvif, &OnvifClient::streamUriReady, this, &CameraProber::onOnvifStreamUri);
    connect(m_onvif, &OnvifClient::queryFailed, this, &CameraProber::onOnvifFailed);
    setState(State::Probing, QStringLiteral("Querying ONVIF…"));
    tryNextOnvifEndpoint();
}

void CameraProber::tryNextOnvifEndpoint()
{
    if (m_nextEndpoint >= m_onvifEndpoints.size()) {
        startRtspPhase();
        return;
    }
    m_onvifStep = OnvifStep::Capabilities;
    const quint16 port = static_cast<quint16>(m_onvifEndpoints.at(m_nextEndpoint++).toUInt());
    m_onvif->fetchCapabilities(m_opts.host, port, m_opts.user, m_opts.pass);
}

void CameraProber::onOnvifCapabilities(const OnvifCapabilities &caps)
{
    if (!caps.hasMedia || caps.mediaXAddr.isEmpty()) {
        m_onvifError = QStringLiteral("ONVIF device has no media service");
        startRtspPhase();
        return;
    }
    // Cameras behind NAT or with stale config report unreachable addresses; keep their port and path only.
    QUrl media(caps.mediaXAddr);
    media.setHost(m_opts.host);
    m_mediaXAddr = media.toString();
    m_onvifStep = OnvifStep::Profiles;
    m_onvif->fetchProfiles(m_mediaXAddr, m_opts.user, m_opts.pass);
}

void CameraProber::onOnvifProfiles(const QList<OnvifProfile> &profiles)
{
    m_profiles = profiles;
    m_nextProfile = 0;
    if (profiles.isEmpty()) {
        m_onvifError = QStringLiteral("ONVIF: no video profiles");
        startRtspPhase();
        return;
    }
    m_onvifStep = OnvifStep::StreamUri;
    requestNextStreamUri();
}

void CameraProber::requestNextStreamUri()
{
    if (m_nextProfile >= m_profiles.size()) {
        m_onvifStep = OnvifStep::Done;
        startRtspPhase();
        return;
    }
    m_onvif->fetchStreamUri(m_mediaXAddr, m_profiles.at(m_nextProfile++).token, m_opts.user, m_opts.pass);
}

void CameraProber::onOnvifStreamUri(const QString &token, const QString &uri)
{
    const QUrl u(uri);
    OnvifProfile profile;
    for (const OnvifProfile &p : std::as_const(m_profiles))
        if (p.token == token)
            profile = p;

    if (u.isValid() && u.scheme().compare(QStringLiteral("rtsp"), Qt::CaseInsensitive) == 0) {
        const QString path = pathOf(u);
        const quint16 port = static_cast<quint16>(u.port(554));
        // Several profiles may share one encoder / URL; list each URL once.
        bool known = false;
        for (const DiscoveredStream &s : std::as_const(m_streams))
            known = known || (s.pathAndQuery == path && s.port == port);
        if (!known) {
            DiscoveredStream &s = streamFor(path, port);
            s.name = profile.name.isEmpty() ? token : profile.name;
            s.format.codec = MediaInfo::normaliseCodec(profile.encoding);
            s.format.width = profile.width;
            s.format.height = profile.height;
            s.format.fps = profile.frameRateLimit;
            s.format.bitrateKbps = profile.bitrateKbps;
            s.govLength = profile.govLength;
            s.sources = {QStringLiteral("ONVIF")};
            m_onvifOk = true;
            emit streamUpdated(s);
        }
    }
    requestNextStreamUri();
}

void CameraProber::onOnvifFailed(const QString &error)
{
    switch (m_onvifStep) {
    case OnvifStep::Capabilities:
        m_onvifError = error;
        if (looksLikeAuthError(error))
            startRtspPhase(); // the service exists; other ports will not accept us either
        else
            tryNextOnvifEndpoint();
        break;
    case OnvifStep::Profiles:
        m_onvifError = error;
        startRtspPhase();
        break;
    case OnvifStep::StreamUri:
        requestNextStreamUri();
        break;
    case OnvifStep::Done:
        break;
    }
}

// -----------------------------------------------------------------------------
// RTSP
// -----------------------------------------------------------------------------
RtspDescriber *CameraProber::describerFor(quint16 port)
{
    if (auto *d = m_describers.value(port))
        return d;
    auto *d = new RtspDescriber(m_opts.host, port, m_opts.user, m_opts.pass, m_opts.timeoutMs, this);
    connect(d, &RtspDescriber::described, this, &CameraProber::onDescribed);
    m_describers.insert(port, d);
    return d;
}

void CameraProber::startRtspPhase()
{
    m_onvifStep = OnvifStep::Done;
    m_candidates.clear();
    m_nextCandidate = 0;

    if (!m_streams.isEmpty()) {
        // ONVIF told us the URLs: only confirm them.
        setState(State::Probing, QStringLiteral("Reading stream details…"));
        for (const DiscoveredStream &s : std::as_const(m_streams))
            m_candidates.append({s.pathAndQuery, s.port, kKnownStream});
        describeNext();
        return;
    }

    // No ONVIF: guess, one path family at a time, most likely families first.
    setState(State::Probing, QStringLiteral("Trying stream paths…"));
    QList<QStringList> families;
    for (const PathFamily &f : pathFamilies())
        families.append(f.paths);

    auto familyOf = [&](const QString &path) {
        for (int i = 0; i < families.size(); ++i)
            if (families.at(i).contains(path, Qt::CaseInsensitive))
                return i;
        families.append({path});
        return static_cast<int>(families.size() - 1);
    };

    QList<int> order;
    auto prefer = [&](int family) {
        if (!order.contains(family))
            order.append(family);
    };
    if (!m_opts.preferredPath.trimmed().isEmpty())
        prefer(familyOf(normalisePath(m_opts.preferredPath)));
    for (const QString &p : std::as_const(m_opts.knownPaths))
        prefer(familyOf(normalisePath(p)));
    if (!m_opts.vendorHint.isEmpty()) {
        const QList<PathFamily> &table = pathFamilies();
        for (int i = 0; i < table.size(); ++i) {
            const QString pattern = QString::fromLatin1(table.at(i).vendorPattern);
            if (!pattern.isEmpty() && m_opts.vendorHint.contains(QRegularExpression(pattern, QRegularExpression::CaseInsensitiveOption)))
                prefer(i);
        }
    }
    for (int i = 0; i < families.size(); ++i)
        prefer(i);

    // Some firmwares answer every path (with their default stream) once logged in.
    // A random path tells us whether a 200 means anything.
    const QString canary = QStringLiteral("/qtrtspviewer-%1").arg(QRandomGenerator::global()->generate(), 8, 16, QLatin1Char('0'));
    m_candidates.append({canary, m_opts.rtspPort, kCanary});

    QSet<QString> seen;
    for (int fam : std::as_const(order)) {
        for (const QString &p : families.at(fam)) {
            if (seen.contains(p))
                continue;
            seen.insert(p);
            m_candidates.append({p, m_opts.rtspPort, fam});
        }
    }
    describeNext();
}

void CameraProber::describeNext()
{
    while (!m_rtspStopped && m_nextCandidate < m_candidates.size()) {
        const Candidate &c = m_candidates.at(m_nextCandidate++);
        if (m_lockedFamily >= 0 && c.family >= 0 && c.family != m_lockedFamily)
            continue;
        describerFor(c.port)->describe(c.path);
        return;
    }
    startDeepPhase();
}

void CameraProber::onDescribed(const RtspDescriber::Result &r)
{
    if (!r.server.isEmpty())
        m_server = QString::fromLatin1(r.server);

    int family = kKnownStream;
    for (const Candidate &c : std::as_const(m_candidates))
        if (c.path == r.pathAndQuery)
            family = c.family;
    const quint16 port = static_cast<quint16>(m_describers.key(qobject_cast<RtspDescriber *>(sender()), m_opts.rtspPort));

    const QString outcome = r.code > 0 ? QStringLiteral("%1 %2").arg(r.code).arg(r.message) : r.message;
    m_tried.append(QStringLiteral("%1 → %2%3").arg(r.pathAndQuery, outcome, family == kCanary ? QStringLiteral("  (random path test)") : QString()));

    if (family == kCanary) {
        // Only a 200 is informative; 401/404/closed are all fine (some cameras even 401 unknown paths).
        if (r.code == 200) {
            m_catchAll = true;
            m_catchAllFingerprint = fingerprintOf(MediaInfo::parseSdp(r.body));
        }
        describeNext();
        return;
    }

    if (r.code == 200) {
        const SdpInfo sdp = MediaInfo::parseSdp(r.body);
        const bool guessed = family >= 0;

        DiscoveredStream draft;
        bool exists = false;
        for (const DiscoveredStream &o : std::as_const(m_streams)) {
            if (o.pathAndQuery == r.pathAndQuery && o.port == port) {
                draft = o;
                exists = true;
            }
        }
        if (!exists) {
            draft.pathAndQuery = r.pathAndQuery;
            draft.port = port;
            draft.name = r.pathAndQuery;
        }

        bool learned = false;
        if (!sdp.video.codec.isEmpty()) {
            if (!draft.format.codec.isEmpty() && draft.format.codec != sdp.video.codec)
                draft.onvifCodec = draft.format.codec; // ONVIF Media v1 has no H.265 enum
            draft.format.codec = sdp.video.codec;
            learned = true;
        }
        if (sdp.video.hasResolution()) {
            draft.format.width = sdp.video.width;
            draft.format.height = sdp.video.height;
            learned = true;
        }
        if (sdp.video.fps > 0.0 && draft.format.fps <= 0.0) {
            draft.format.fps = sdp.video.fps;
            learned = true;
        }
        if (sdp.video.bitrateKbps > 0 && draft.format.bitrateKbps <= 0)
            draft.format.bitrateKbps = sdp.video.bitrateKbps;
        draft.audioCodec = sdp.audioCodec;
        draft.parameterSets = sdp.parameterSets;
        if (learned && !draft.sources.contains(QStringLiteral("SDP")))
            draft.sources.append(QStringLiteral("SDP"));
        draft.rtspCode = 200;
        draft.working = true;

        if (guessed && m_catchAll && fingerprintOf(sdp) == m_catchAllFingerprint && family != m_lockedFamily) {
            // Indistinguishable from the "any path" answer: proves nothing about this family.
            if (m_catchAllStream.pathAndQuery.isEmpty())
                m_catchAllStream = draft;
            describeNext();
            return;
        }

        // Some firmwares serve the same encoder under several real paths.
        if (guessed && !draft.parameterSets.isEmpty()) {
            for (const DiscoveredStream &o : std::as_const(m_streams)) {
                if (o.pathAndQuery != draft.pathAndQuery && o.working && o.parameterSets == draft.parameterSets && o.format.codec == draft.format.codec) {
                    draft.aliasOf = o.name;
                    break;
                }
            }
        }
        if (guessed && m_lockedFamily < 0)
            m_lockedFamily = family;

        DiscoveredStream &s = streamFor(draft.pathAndQuery, port);
        s = draft;
        emit streamUpdated(s);
    } else if (r.code == 401) {
        // Stop right here: more attempts with a bad (or no) login can lock the account.
        m_rtspStopped = true;
        const bool rejected = r.authSent;
        m_state = rejected ? State::AuthFailed : State::AuthRequired;
        for (DiscoveredStream &s : m_streams) {
            if (!s.working) {
                s.rtspCode = 401;
                s.note = rejected ? QStringLiteral("Credentials rejected") : QStringLiteral("Login required");
                emit streamUpdated(s);
            }
        }
    } else if (family == kKnownStream) {
        DiscoveredStream &s = streamFor(r.pathAndQuery, port);
        s.rtspCode = r.code;
        s.note = QStringLiteral("DESCRIBE failed: %1").arg(outcome);
        emit streamUpdated(s);
    }
    describeNext();
}

// -----------------------------------------------------------------------------
// Deep probe
// -----------------------------------------------------------------------------
void CameraProber::startDeepPhase()
{
    // Camera answers every path the same way and no path stood out: list that one stream.
    if (m_streams.isEmpty() && !m_catchAllStream.pathAndQuery.isEmpty()) {
        DiscoveredStream &s = streamFor(m_catchAllStream.pathAndQuery, m_catchAllStream.port);
        s = m_catchAllStream;
        s.note = QStringLiteral("Camera answers on any path; this is its default stream");
        emit streamUpdated(s);
    }

    m_probeQueue.clear();
    if (m_opts.deepProbe) {
        for (const DiscoveredStream &s : std::as_const(m_streams))
            if (s.working && s.aliasOf.isEmpty() && (!s.format.hasResolution() || s.format.fps <= 0.0 || s.format.codec.isEmpty()))
                m_probeQueue.append(s.pathAndQuery);
    }
    probeNext();
}

void CameraProber::probeNext()
{
    if (m_probeQueue.isEmpty()) {
        finish();
        return;
    }
    const QString path = m_probeQueue.takeFirst();
    DiscoveredStream *target = nullptr;
    for (DiscoveredStream &s : m_streams)
        if (s.pathAndQuery == path)
            target = &s;
    if (!target) {
        probeNext();
        return;
    }
    setState(State::Probing, QStringLiteral("Measuring %1…").arg(target->name));

    m_probe = new StreamProbe(this);
    connect(m_probe, &StreamProbe::finished, this, [this, path](const VideoFormat &fmt, const QString &error) {
        for (DiscoveredStream &s : m_streams) {
            if (s.pathAndQuery != path)
                continue;
            if (error.isEmpty()) {
                if (!fmt.codec.isEmpty())
                    s.format.codec = fmt.codec;
                if (!s.format.hasResolution() && fmt.hasResolution()) {
                    s.format.width = fmt.width;
                    s.format.height = fmt.height;
                }
                if (s.format.fps <= 0.0)
                    s.format.fps = fmt.fps;
                if (s.format.bitrateKbps <= 0)
                    s.format.bitrateKbps = fmt.bitrateKbps;
                if (!s.sources.contains(QStringLiteral("FFmpeg")))
                    s.sources.append(QStringLiteral("FFmpeg"));
            } else {
                s.note = QStringLiteral("Probe failed: %1").arg(error);
            }
            emit streamUpdated(s);
        }
        m_probe->deleteLater();
        probeNext();
    });
    m_probe->start(urlFor(*target), qMax(6000, m_opts.timeoutMs * 4));
}

// -----------------------------------------------------------------------------
void CameraProber::finish()
{
    int working = 0;
    for (const DiscoveredStream &s : std::as_const(m_streams))
        working += s.working ? 1 : 0;
    const QString via = m_onvifOk ? QStringLiteral(" (ONVIF)") : QString();

    if (m_state == State::AuthFailed)
        setState(State::AuthFailed, QStringLiteral("Credentials rejected – set the login for this camera"));
    else if (m_state == State::AuthRequired)
        setState(State::AuthRequired, QStringLiteral("Login required – set the login for this camera"));
    else if (m_streams.isEmpty())
        setState(State::NoStreams, QStringLiteral("No stream found (%1 URLs tried)").arg(m_tried.size()));
    else
        setState(State::Done, QStringLiteral("%1 stream(s)%2").arg(working).arg(via));
    emit finished();
}
