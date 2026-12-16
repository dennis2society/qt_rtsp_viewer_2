#include "rtspdiscoverydialog.h"
#include "streamstatemanager.h"

#include <QAbstractSocket>
#include <QApplication>
#include <QBrush>
#include <QCheckBox>
#include <QClipboard>
#include <QColor>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QHostAddress>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QNetworkInterface>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QSpinBox>
#include <QTcpSocket>
#include <QTimer>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>

#include <memory>
#include <utility>

namespace
{
constexpr quint32 kMaxHosts = 65536; // a /16
constexpr int kMaxPorts = 16;
constexpr int kMaxReplyBytes = 8192;
constexpr int kParallelCameraProbes = 4;
constexpr int kWsDiscoveryMs = 3000;

enum Column {
    ColName,
    ColCodec,
    ColResolution,
    ColFps,
    ColBitrate,
    ColUrl,
    ColInfo,
    ColCount
};

enum ItemRole {
    RoleKey = Qt::UserRole, // camera key (top level) or path (stream)
    RolePort,
    RoleWorking,
    RoleSortKey,
};

bool parseIPv4(const QString &text, quint32 &out)
{
    QHostAddress addr;
    if (!addr.setAddress(text.trimmed()) || addr.protocol() != QAbstractSocket::IPv4Protocol)
        return false;
    bool ok = false;
    out = addr.toIPv4Address(&ok);
    return ok;
}

bool parsePortList(const QString &text, QList<quint16> &ports, QString &bad)
{
    ports.clear();
    const QStringList parts = text.split(QRegularExpression(QStringLiteral("[,;\\s]+")), Qt::SkipEmptyParts);
    for (const QString &p : parts) {
        bool ok = false;
        const uint v = p.toUInt(&ok);
        if (!ok || v == 0 || v > 65535) {
            bad = p;
            return false;
        }
        if (!ports.contains(static_cast<quint16>(v)))
            ports.append(static_cast<quint16>(v));
    }
    return true;
}

/// Paths in other cameras' URLs may carry their credentials ("/user=x&password=y...");
/// never send those to a different host.
bool pathCarriesSecret(const QString &path)
{
    static const QRegularExpression re(QStringLiteral("pass(word)?=|pwd=|user(name)?="), QRegularExpression::CaseInsensitiveOption);
    return re.match(path).hasMatch();
}
} // namespace

// -----------------------------------------------------------------------------
RtspDiscoveryDialog::RtspDiscoveryDialog(QWidget *parent)
    : QDialog(parent)
{
    setWindowTitle(QStringLiteral("Discover RTSP Cameras"));
    resize(1100, 720);

    auto *mainLay = new QVBoxLayout(this);

    // -- Scan settings -----------------------------------------------
    auto *scanGroup = new QGroupBox(QStringLiteral("Scan"));
    auto *scanLay = new QGridLayout(scanGroup);

    scanLay->addWidget(new QLabel(QStringLiteral("Start IP:")), 0, 0);
    m_startIpEdit = new QLineEdit;
    m_startIpEdit->setPlaceholderText(QStringLiteral("e.g. 192.168.1.1"));
    scanLay->addWidget(m_startIpEdit, 0, 1);

    scanLay->addWidget(new QLabel(QStringLiteral("End IP:")), 0, 2);
    m_endIpEdit = new QLineEdit;
    m_endIpEdit->setPlaceholderText(QStringLiteral("e.g. 192.168.1.254"));
    scanLay->addWidget(m_endIpEdit, 0, 3);

    auto *tuneLay = new QHBoxLayout;
    tuneLay->addWidget(new QLabel(QStringLiteral("Timeout:")));
    m_timeoutSpin = new QSpinBox;
    m_timeoutSpin->setRange(100, 10000);
    m_timeoutSpin->setSingleStep(100);
    m_timeoutSpin->setValue(800);
    m_timeoutSpin->setSuffix(QStringLiteral(" ms"));
    tuneLay->addWidget(m_timeoutSpin);
    tuneLay->addWidget(new QLabel(QStringLiteral("Parallel:")));
    m_parallelSpin = new QSpinBox;
    m_parallelSpin->setRange(1, 256);
    m_parallelSpin->setValue(64);
    tuneLay->addWidget(m_parallelSpin);
    scanLay->addLayout(tuneLay, 0, 4);

    scanLay->addWidget(new QLabel(QStringLiteral("RTSP ports:")), 1, 0);
    m_portsEdit = new QLineEdit(QStringLiteral("554, 8554"));
    m_portsEdit->setToolTip(QStringLiteral("Comma-separated list of TCP ports to probe for RTSP"));
    scanLay->addWidget(m_portsEdit, 1, 1);

    scanLay->addWidget(new QLabel(QStringLiteral("ONVIF ports:")), 1, 2);
    m_onvifPortsEdit = new QLineEdit(QStringLiteral("80, 2020, 8000, 8080"));
    m_onvifPortsEdit->setToolTip(QStringLiteral("HTTP ports tried for the ONVIF device service when WS-Discovery did not report one"));
    scanLay->addWidget(m_onvifPortsEdit, 1, 3);

    auto *optLay = new QHBoxLayout;
    m_wsDiscoveryCheck = new QCheckBox(QStringLiteral("ONVIF WS-Discovery"));
    m_wsDiscoveryCheck->setChecked(true);
    m_wsDiscoveryCheck->setToolTip(QStringLiteral("Also find ONVIF cameras by multicast, independent of the IP range"));
    m_deepProbeCheck = new QCheckBox(QStringLiteral("Measure unknown details"));
    m_deepProbeCheck->setChecked(true);
    m_deepProbeCheck->setToolTip(
        QStringLiteral("If ONVIF and SDP leave codec, resolution or FPS unknown, open the stream for a few seconds and measure them (FFmpeg)"));
    optLay->addWidget(m_wsDiscoveryCheck);
    optLay->addWidget(m_deepProbeCheck);
    scanLay->addLayout(optLay, 1, 4);

    mainLay->addWidget(scanGroup);

    // -- Login -------------------------------------------------------
    auto *loginGroup = new QGroupBox(QStringLiteral("Default login and path (per camera: \"Set Login…\")"));
    auto *loginLay = new QGridLayout(loginGroup);
    loginLay->addWidget(new QLabel(QStringLiteral("Username:")), 0, 0);
    m_userEdit = new QLineEdit;
    m_userEdit->setToolTip(QStringLiteral("Used for all cameras without their own login. If empty, logins from the URL history are used."));
    loginLay->addWidget(m_userEdit, 0, 1);
    loginLay->addWidget(new QLabel(QStringLiteral("Password:")), 0, 2);
    m_passEdit = new QLineEdit;
    m_passEdit->setEchoMode(QLineEdit::Password);
    loginLay->addWidget(m_passEdit, 0, 3);
    loginLay->addWidget(new QLabel(QStringLiteral("Preferred path:")), 0, 4);
    m_pathEdit = new QLineEdit;
    m_pathEdit->setPlaceholderText(QStringLiteral("optional, e.g. /stream1"));
    m_pathEdit->setToolTip(QStringLiteral("Tried first on cameras without ONVIF"));
    loginLay->addWidget(m_pathEdit, 0, 5);
    mainLay->addWidget(loginGroup);

    // -- Controls ----------------------------------------------------
    auto *ctrlLay = new QHBoxLayout;
    m_scanBtn = new QPushButton(QStringLiteral("Scan"));
    m_stopBtn = new QPushButton(QStringLiteral("Stop"));
    m_stopBtn->setEnabled(false);
    m_progress = new QProgressBar;
    m_progress->setRange(0, 1);
    m_progress->setValue(0);
    ctrlLay->addWidget(m_scanBtn);
    ctrlLay->addWidget(m_stopBtn);
    ctrlLay->addWidget(m_progress, 1);
    mainLay->addLayout(ctrlLay);

    m_statusLabel = new QLabel(QStringLiteral("Idle"));
    m_statusLabel->setStyleSheet(QStringLiteral("color:gray;"));
    mainLay->addWidget(m_statusLabel);

    // -- Results -----------------------------------------------------
    m_tree = new QTreeWidget;
    m_tree->setColumnCount(ColCount);
    m_tree->setHeaderLabels({QStringLiteral("Camera / Stream"),
                             QStringLiteral("Codec"),
                             QStringLiteral("Resolution"),
                             QStringLiteral("FPS"),
                             QStringLiteral("Bitrate"),
                             QStringLiteral("URL"),
                             QStringLiteral("Info")});
    m_tree->setSelectionMode(QAbstractItemView::SingleSelection);
    m_tree->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_tree->setUniformRowHeights(true);
    m_tree->setExpandsOnDoubleClick(false);
    m_tree->header()->setStretchLastSection(true);
    m_tree->setColumnWidth(ColName, 210);
    m_tree->setColumnWidth(ColCodec, 60);
    m_tree->setColumnWidth(ColResolution, 90);
    m_tree->setColumnWidth(ColFps, 45);
    m_tree->setColumnWidth(ColBitrate, 80);
    m_tree->setColumnWidth(ColUrl, 330);
    mainLay->addWidget(m_tree, 1);

    auto *resLay = new QHBoxLayout;
    m_openBtn = new QPushButton(QStringLiteral("Open in New Tab"));
    m_copyBtn = new QPushButton(QStringLiteral("Copy URL"));
    m_copyBtn->setToolTip(QStringLiteral("Copies the URL including the password"));
    m_reprobeBtn = new QPushButton(QStringLiteral("Probe Again"));
    m_loginBtn = new QPushButton(QStringLiteral("Set Login…"));
    auto *closeBtn = new QPushButton(QStringLiteral("Close"));
    resLay->addWidget(m_openBtn);
    resLay->addWidget(m_copyBtn);
    resLay->addWidget(m_reprobeBtn);
    resLay->addWidget(m_loginBtn);
    resLay->addStretch();
    resLay->addWidget(closeBtn);
    mainLay->addLayout(resLay);

    m_wsd = new WsDiscovery(this);
    connect(m_wsd, &WsDiscovery::deviceFound, this, &RtspDiscoveryDialog::onWsDevice);
    connect(m_wsd, &WsDiscovery::finished, this, [this]() {
        launchCameraProbes();
        updateScanStatus();
    });

    connect(m_scanBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::startScan);
    connect(m_stopBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::stopScan);
    connect(m_openBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::openSelected);
    connect(m_copyBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::copySelectedUrl);
    connect(m_reprobeBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::reprobeSelected);
    connect(m_loginBtn, &QPushButton::clicked, this, &RtspDiscoveryDialog::setLoginForSelected);
    connect(closeBtn, &QPushButton::clicked, this, &QDialog::close);
    connect(m_tree, &QTreeWidget::itemSelectionChanged, this, &RtspDiscoveryDialog::updateButtons);
    connect(m_tree, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem *item) {
        if (item->parent())
            openSelected();
        else
            item->setExpanded(!item->isExpanded());
    });

    updateButtons();
    prefillLocalSubnet();
}

RtspDiscoveryDialog::~RtspDiscoveryDialog()
{
    // Probe lambdas reference this dialog; sever them before children are destroyed.
    m_scanning = false;
    m_probeQueue.clear();
    for (Camera &cam : m_cameras) {
        if (cam.prober) {
            cam.prober->disconnect(this);
            delete cam.prober;
        }
    }
    const auto sockets = findChildren<QTcpSocket *>(QString(), Qt::FindDirectChildrenOnly);
    for (QTcpSocket *sock : sockets) {
        sock->disconnect();
        sock->abort();
    }
}

// -----------------------------------------------------------------------------
void RtspDiscoveryDialog::prefillLocalSubnet()
{
    const auto ifaces = QNetworkInterface::allInterfaces();
    for (const QNetworkInterface &iface : ifaces) {
        const auto flags = iface.flags();
        if (!(flags & QNetworkInterface::IsUp) || !(flags & QNetworkInterface::IsRunning) || (flags & QNetworkInterface::IsLoopBack))
            continue;
        for (const QNetworkAddressEntry &entry : iface.addressEntries()) {
            const QHostAddress ip = entry.ip();
            if (ip.protocol() != QAbstractSocket::IPv4Protocol)
                continue;
            // Default to the local /24 to keep the initial scan short.
            const quint32 base = ip.toIPv4Address() & 0xFFFFFF00u;
            m_startIpEdit->setText(QHostAddress(base | 1u).toString());
            m_endIpEdit->setText(QHostAddress(base | 254u).toString());
            return;
        }
    }
}

// -----------------------------------------------------------------------------
// Scan control
// -----------------------------------------------------------------------------
void RtspDiscoveryDialog::startScan()
{
    if (m_scanning)
        return;

    quint32 startIp = 0, endIp = 0;
    if (!parseIPv4(m_startIpEdit->text(), startIp) || !parseIPv4(m_endIpEdit->text(), endIp)) {
        QMessageBox::warning(this, windowTitle(), QStringLiteral("Please enter valid IPv4 start and end addresses."));
        return;
    }
    if (startIp > endIp)
        std::swap(startIp, endIp);
    if (endIp - startIp >= kMaxHosts) {
        QMessageBox::warning(this, windowTitle(), QStringLiteral("Range too large (max %1 addresses).").arg(kMaxHosts));
        return;
    }

    QList<quint16> ports;
    QString bad;
    if (!parsePortList(m_portsEdit->text(), ports, bad) || !parsePortList(m_onvifPortsEdit->text(), m_onvifPorts, bad)) {
        QMessageBox::warning(this, windowTitle(), QStringLiteral("Invalid port: %1").arg(bad));
        return;
    }
    if (ports.isEmpty() || ports.size() > kMaxPorts || m_onvifPorts.size() > kMaxPorts) {
        QMessageBox::warning(this, windowTitle(), QStringLiteral("Specify between 1 and %1 RTSP ports (and at most %1 ONVIF ports).").arg(kMaxPorts));
        return;
    }

    // Fresh start: drop earlier results and any probes still running.
    m_probeQueue.clear();
    for (Camera &cam : m_cameras) {
        if (cam.prober) {
            cam.prober->disconnect(this);
            cam.prober->deleteLater();
        }
    }
    m_cameras.clear();
    m_tree->clear();

    m_targets.clear();
    for (quint64 ip = startIp; ip <= endIp; ++ip)
        for (quint16 port : ports)
            m_targets.append({static_cast<quint32>(ip), port});

    m_nextTarget = 0;
    m_done = 0;
    m_progress->setRange(0, m_targets.size());
    m_progress->setValue(0);
    if (m_wsDiscoveryCheck->isChecked())
        m_wsd->start(kWsDiscoveryMs);
    setScanning(true);
    launchProbes();
}

void RtspDiscoveryDialog::stopScan()
{
    m_scanning = false;
    m_nextTarget = m_targets.size();
    const auto sockets = findChildren<QTcpSocket *>(QString(), Qt::FindDirectChildrenOnly);
    for (QTcpSocket *sock : sockets)
        finishProbe(sock, false, QByteArray());
    if (m_wsd->isRunning())
        m_wsd->stop();

    m_probeQueue.clear();
    for (Camera &cam : m_cameras) {
        if (cam.prober && cam.prober->state() == CameraProber::State::Probing) {
            cam.prober->disconnect(this);
            cam.prober->deleteLater();
            cam.prober = nullptr;
            if (cam.item)
                cam.item->setText(ColInfo, QStringLiteral("Stopped"));
        }
    }
    setScanning(false);
}

void RtspDiscoveryDialog::setScanning(bool scanning)
{
    m_scanning = scanning;
    m_startIpEdit->setEnabled(!scanning);
    m_endIpEdit->setEnabled(!scanning);
    m_portsEdit->setEnabled(!scanning);
    m_onvifPortsEdit->setEnabled(!scanning);
    m_timeoutSpin->setEnabled(!scanning);
    m_parallelSpin->setEnabled(!scanning);
    updateScanStatus();
}

int RtspDiscoveryDialog::activeCameraProbes() const
{
    int n = 0;
    for (const Camera &cam : m_cameras)
        n += (cam.prober && cam.prober->state() == CameraProber::State::Probing) ? 1 : 0;
    return n;
}

void RtspDiscoveryDialog::updateScanStatus()
{
    const int probing = activeCameraProbes() + m_probeQueue.size();
    const bool busy = m_scanning || m_wsd->isRunning() || probing > 0;
    m_scanBtn->setEnabled(!m_scanning);
    m_stopBtn->setEnabled(busy);

    int cameras = 0, streams = 0;
    for (const Camera &cam : m_cameras) {
        cameras += cam.rtspConfirmed || !cam.onvifXAddrs.isEmpty() ? 1 : 0;
        if (cam.item)
            for (int i = 0; i < cam.item->childCount(); ++i)
                streams += cam.item->child(i)->data(0, RoleWorking).toBool() ? 1 : 0;
    }
    QStringList parts;
    if (m_scanning)
        parts << QStringLiteral("Scanning %1 of %2 endpoints").arg(m_done).arg(m_targets.size());
    if (m_wsd->isRunning())
        parts << QStringLiteral("WS-Discovery running");
    if (probing > 0)
        parts << QStringLiteral("examining %1 camera(s)").arg(probing);
    const QString found = QStringLiteral("%1 camera(s), %2 stream(s) found").arg(cameras).arg(streams);
    m_statusLabel->setText(parts.isEmpty() ? (m_targets.isEmpty() ? QStringLiteral("Idle") : QStringLiteral("Done – ") + found)
                                           : parts.join(QStringLiteral(", ")) + QStringLiteral(" – ") + found);
}

// -----------------------------------------------------------------------------
// Range scan (TCP connect + RTSP OPTIONS)
// -----------------------------------------------------------------------------
void RtspDiscoveryDialog::launchProbes()
{
    while (m_scanning && m_active < m_parallelSpin->value() && m_nextTarget < m_targets.size())
        startProbe(m_targets.at(m_nextTarget++));

    if (m_scanning && m_active == 0 && m_nextTarget >= m_targets.size())
        setScanning(false);
}

void RtspDiscoveryDialog::startProbe(const Target &t)
{
    auto *sock = new QTcpSocket(this);
    auto *timer = new QTimer(sock);
    auto buffer = std::make_shared<QByteArray>();
    const QString host = QHostAddress(t.ip).toString();
    const quint16 port = t.port;
    sock->setProperty("host", host);
    sock->setProperty("port", port);
    ++m_active;

    timer->setSingleShot(true);
    connect(timer, &QTimer::timeout, sock, [this, sock, buffer]() {
        finishProbe(sock, sock->state() == QAbstractSocket::ConnectedState, *buffer);
    });
    connect(sock, &QTcpSocket::connected, sock, [sock, host, port]() {
        const QByteArray req =
            "OPTIONS rtsp://" + host.toLatin1() + ':' + QByteArray::number(port) + "/ RTSP/1.0\r\nCSeq: 1\r\nUser-Agent: QtRtspViewer\r\n\r\n";
        sock->write(req);
    });
    connect(sock, &QTcpSocket::readyRead, sock, [this, sock, buffer]() {
        buffer->append(sock->read(kMaxReplyBytes - buffer->size()));
        if (buffer->contains("\r\n\r\n") || buffer->size() >= kMaxReplyBytes)
            finishProbe(sock, true, *buffer);
    });
    connect(sock, &QTcpSocket::errorOccurred, sock, [this, sock, buffer](QAbstractSocket::SocketError) {
        // A peer closing after replying still counts as an open port.
        finishProbe(sock, !buffer->isEmpty(), *buffer);
    });

    sock->connectToHost(host, port);
    timer->start(m_timeoutSpin->value());
}

void RtspDiscoveryDialog::finishProbe(QTcpSocket *sock, bool open, const QByteArray &reply)
{
    if (sock->property("done").toBool())
        return;
    sock->setProperty("done", true);
    sock->disconnect();
    if (auto *timer = sock->findChild<QTimer *>())
        timer->stop();

    const QString host = sock->property("host").toString();
    const quint16 port = static_cast<quint16>(sock->property("port").toUInt());
    sock->abort();
    sock->deleteLater();

    --m_active;
    ++m_done;
    m_progress->setValue(m_done);

    if (open) {
        Camera &cam = cameraFor(host, port);
        cam.rtspConfirmed = reply.startsWith("RTSP/");
        if (cam.rtspConfirmed) {
            for (const QByteArray &line : reply.split('\n')) {
                if (line.toLower().startsWith("server:")) {
                    cam.server = QString::fromLatin1(line.mid(7).trimmed());
                    break;
                }
            }
            queueProbe(cam.key);
        }
        refreshCameraItem(cam);
    }

    launchProbes();
    updateScanStatus();
}

// -----------------------------------------------------------------------------
// Cameras
// -----------------------------------------------------------------------------
RtspDiscoveryDialog::Camera &RtspDiscoveryDialog::cameraFor(const QString &host, quint16 port)
{
    const QString key = host + QLatin1Char(':') + QString::number(port);
    auto it = m_cameras.find(key);
    if (it != m_cameras.end())
        return it.value();

    Camera cam;
    cam.key = key;
    cam.host = host;
    cam.port = port;

    // Keep cameras sorted by address.
    quint32 ip = 0;
    parseIPv4(host, ip);
    const qulonglong sortKey = (static_cast<qulonglong>(ip) << 16) | port;
    int row = 0;
    while (row < m_tree->topLevelItemCount() && m_tree->topLevelItem(row)->data(0, RoleSortKey).toULongLong() < sortKey)
        ++row;
    cam.item = new QTreeWidgetItem;
    cam.item->setData(0, RoleKey, key);
    cam.item->setData(0, RoleSortKey, sortKey);
    m_tree->insertTopLevelItem(row, cam.item);
    cam.item->setExpanded(true);
    return m_cameras.insert(key, cam).value();
}

void RtspDiscoveryDialog::onWsDevice(const WsDiscovery::Device &d)
{
    // WS-Discovery does not tell the RTSP port; use the camera already found on this host, else the first RTSP port.
    QString key;
    for (const Camera &c : std::as_const(m_cameras))
        if (c.host == d.host && key.isEmpty())
            key = c.key;
    quint16 port = 554;
    QList<quint16> rtspPorts;
    QString bad;
    if (parsePortList(m_portsEdit->text(), rtspPorts, bad) && !rtspPorts.isEmpty())
        port = rtspPorts.first();

    Camera &cam = key.isEmpty() ? cameraFor(d.host, port) : m_cameras[key];
    cam.onvifXAddrs = d.xaddrs;
    cam.model = d.hardware.isEmpty() ? d.name : d.hardware;
    queueProbe(cam.key);
    refreshCameraItem(cam);
    updateScanStatus();
}

void RtspDiscoveryDialog::queueProbe(const QString &key)
{
    const Camera &cam = m_cameras[key];
    if (m_probeQueue.contains(key) || (cam.prober && cam.prober->state() == CameraProber::State::Probing))
        return;
    m_probeQueue.append(key);
    launchCameraProbes();
}

void RtspDiscoveryDialog::launchCameraProbes()
{
    // Wait for WS-Discovery: it may still deliver the ONVIF address of a camera.
    if (m_wsd->isRunning())
        return;

    while (!m_probeQueue.isEmpty() && activeCameraProbes() < kParallelCameraProbes) {
        const QString key = m_probeQueue.takeFirst();
        auto it = m_cameras.find(key);
        if (it == m_cameras.end())
            continue;
        Camera &cam = it.value();

        if (cam.prober) {
            cam.prober->disconnect(this);
            cam.prober->deleteLater();
        }
        while (cam.item->childCount() > 0)
            delete cam.item->takeChild(0);

        CameraProber::Options o;
        QString loginSource;
        resolveLogin(cam, o.user, o.pass, loginSource);
        o.host = cam.host;
        o.rtspPort = cam.port;
        o.preferredPath = m_pathEdit->text().trimmed();
        o.knownPaths = knownPathsFor(cam.host);
        o.onvifXAddrs = cam.onvifXAddrs;
        o.onvifPorts = m_onvifPorts;
        o.vendorHint = (cam.server + QLatin1Char(' ') + cam.model).trimmed();
        o.timeoutMs = qMax(2000, m_timeoutSpin->value() * 3);
        o.deepProbe = m_deepProbeCheck->isChecked();

        cam.prober = new CameraProber(o, this);
        cam.prober->setProperty("loginSource", loginSource);
        connect(cam.prober, &CameraProber::streamUpdated, this, [this, key](const DiscoveredStream &s) {
            onStreamUpdated(key, s);
        });
        connect(cam.prober, &CameraProber::stateChanged, this, [this, key]() {
            onProberState(key);
        });
        connect(cam.prober, &CameraProber::finished, this, [this, key]() {
            onProberState(key);
            launchCameraProbes();
            updateScanStatus();
            updateButtons();
        });
        cam.prober->start();
        refreshCameraItem(cam);
    }
    updateScanStatus();
}

void RtspDiscoveryDialog::onProberState(const QString &key)
{
    auto it = m_cameras.find(key);
    if (it != m_cameras.end())
        refreshCameraItem(it.value());
}

void RtspDiscoveryDialog::onStreamUpdated(const QString &key, const DiscoveredStream &s)
{
    auto it = m_cameras.find(key);
    if (it == m_cameras.end() || !it->prober)
        return;
    QTreeWidgetItem *parent = it->item;

    QTreeWidgetItem *item = nullptr;
    for (int i = 0; i < parent->childCount() && !item; ++i) {
        QTreeWidgetItem *c = parent->child(i);
        if (c->data(0, RoleKey).toString() == s.pathAndQuery && c->data(0, RolePort).toUInt() == s.port)
            item = c;
    }
    if (!item) {
        item = new QTreeWidgetItem(parent);
        item->setData(0, RoleKey, s.pathAndQuery);
        item->setData(0, RolePort, s.port);
    }
    item->setData(0, RoleWorking, s.working && s.aliasOf.isEmpty());

    item->setText(ColName, s.name);
    item->setText(ColCodec, s.format.codec);
    item->setText(ColResolution, s.format.resolutionText());
    item->setText(ColFps, s.format.fpsText());
    item->setText(ColBitrate, s.format.bitrateKbps > 0 ? QStringLiteral("%1 kbps").arg(s.format.bitrateKbps) : QString());
    item->setText(ColUrl, it->prober->displayUrlFor(s));

    QStringList info;
    if (!s.aliasOf.isEmpty())
        info << QStringLiteral("Same stream as %1").arg(s.aliasOf);
    if (!s.note.isEmpty())
        info << s.note;
    if (!s.sources.isEmpty())
        info << QStringLiteral("via ") + s.sources.join(QStringLiteral(" + "));
    if (s.govLength > 0)
        info << QStringLiteral("GOP %1").arg(s.govLength);
    if (!s.audioCodec.isEmpty())
        info << QStringLiteral("audio %1").arg(s.audioCodec);
    item->setText(ColInfo, info.join(QStringLiteral(" · ")));
    item->setToolTip(ColUrl, item->text(ColUrl));
    QString tip = item->text(ColInfo);
    if (!s.onvifCodec.isEmpty()) {
        tip += QStringLiteral("\nONVIF reports %1; the stream's SDP shows %2 (ONVIF Media v1 cannot describe H.265).").arg(s.onvifCodec, s.format.codec);
        item->setToolTip(ColCodec, tip.section(QLatin1Char('\n'), 1));
    }
    item->setToolTip(ColInfo, tip);

    const QBrush brush = (s.working && s.aliasOf.isEmpty()) ? QBrush() : QBrush(QColor(Qt::gray));
    for (int c = 0; c < ColCount; ++c)
        item->setForeground(c, brush);
    if (s.working && s.aliasOf.isEmpty() && !s.note.isEmpty())
        item->setForeground(ColInfo, QBrush(QColor(200, 120, 0)));

    updateScanStatus();
    updateButtons();
}

QString RtspDiscoveryDialog::cameraLabel(const Camera &cam) const
{
    return cam.model.isEmpty() ? cam.host : QStringLiteral("%1 %2").arg(cam.model, cam.host);
}

void RtspDiscoveryDialog::refreshCameraItem(const Camera &cam)
{
    QTreeWidgetItem *item = cam.item;
    if (!item)
        return;
    QString label = cam.host;
    if (cam.port != 554)
        label += QLatin1Char(':') + QString::number(cam.port);
    if (!cam.model.isEmpty())
        label += QStringLiteral("  (%1)").arg(cam.model);
    item->setText(ColName, label);

    QString status;
    QColor color = palette().color(QPalette::Text);
    QStringList tip;
    if (cam.prober) {
        status = cam.prober->statusText();
        switch (cam.prober->state()) {
        case CameraProber::State::Done:
            color = QColor(0, 150, 0);
            break;
        case CameraProber::State::AuthRequired:
        case CameraProber::State::AuthFailed:
            color = QColor(200, 120, 0);
            break;
        case CameraProber::State::NoStreams:
            color = Qt::gray;
            break;
        case CameraProber::State::Probing:
            break;
        }
        const QString server = cam.prober->server().isEmpty() ? cam.server : cam.prober->server();
        if (!server.isEmpty())
            status += QStringLiteral(" · ") + server;
        const QString loginSource = cam.prober->property("loginSource").toString();
        tip << QStringLiteral("Login: %1").arg(loginSource);
        if (!cam.prober->triedLog().isEmpty())
            tip << QStringLiteral("DESCRIBE results:") << cam.prober->triedLog();
    } else if (m_probeQueue.contains(cam.key)) {
        status = QStringLiteral("Waiting…");
    } else if (!cam.rtspConfirmed && cam.onvifXAddrs.isEmpty()) {
        status = QStringLiteral("Port open (no RTSP reply)");
        color = Qt::gray;
    }
    if (!cam.onvifXAddrs.isEmpty())
        tip.prepend(QStringLiteral("ONVIF: %1").arg(cam.onvifXAddrs.join(QStringLiteral(", "))));

    item->setText(ColInfo, status);
    item->setForeground(ColInfo, QBrush(color));
    item->setToolTip(ColInfo, tip.join(QLatin1Char('\n')));
    item->setToolTip(ColName, tip.join(QLatin1Char('\n')));
}

void RtspDiscoveryDialog::resolveLogin(const Camera &cam, QString &user, QString &pass, QString &source) const
{
    if (cam.ownLogin) {
        user = cam.user;
        pass = cam.pass;
        source = QStringLiteral("set for this camera");
        return;
    }
    if (!m_userEdit->text().isEmpty()) {
        user = m_userEdit->text();
        pass = m_passEdit->text();
        source = QStringLiteral("default login");
        return;
    }
    // Most recent URL of this host that carries a login.
    QStringList urls{StreamStateManager::instance().lastPlayedUrl()};
    for (const auto &e : StreamStateManager::instance().urlHistory())
        urls.append(e.url);
    for (const QString &s : std::as_const(urls)) {
        const QUrl u(s.trimmed());
        if (u.host().compare(cam.host, Qt::CaseInsensitive) == 0 && !u.userName().isEmpty()) {
            user = u.userName();
            pass = u.password();
            source = QStringLiteral("from URL history");
            return;
        }
    }
    user.clear();
    pass.clear();
    source = QStringLiteral("none");
}

QStringList RtspDiscoveryDialog::knownPathsFor(const QString &host) const
{
    QStringList urls{StreamStateManager::instance().lastPlayedUrl()};
    for (const auto &e : StreamStateManager::instance().urlHistory())
        urls.append(e.url);

    QStringList same, other;
    for (const QString &s : std::as_const(urls)) {
        const QUrl u(s.trimmed());
        if (!u.isValid() || u.scheme().compare(QStringLiteral("rtsp"), Qt::CaseInsensitive) != 0)
            continue;
        QString path = u.path().isEmpty() ? QStringLiteral("/") : u.path();
        if (u.hasQuery())
            path += QLatin1Char('?') + u.query(QUrl::FullyEncoded);
        if (u.host().compare(host, Qt::CaseInsensitive) == 0) {
            if (!same.contains(path))
                same.append(path);
        } else if (!pathCarriesSecret(path) && !other.contains(path)) {
            other.append(path);
        }
    }
    return same + other;
}

// -----------------------------------------------------------------------------
// Selection actions
// -----------------------------------------------------------------------------
RtspDiscoveryDialog::Camera *RtspDiscoveryDialog::selectedCamera()
{
    QTreeWidgetItem *item = m_tree->currentItem();
    if (!item)
        return nullptr;
    if (item->parent())
        item = item->parent();
    auto it = m_cameras.find(item->data(0, RoleKey).toString());
    return it == m_cameras.end() ? nullptr : &it.value();
}

QTreeWidgetItem *RtspDiscoveryDialog::selectedStreamItem()
{
    QTreeWidgetItem *item = m_tree->currentItem();
    if (!item)
        return nullptr;
    if (item->parent())
        return item;
    for (int i = 0; i < item->childCount(); ++i)
        if (item->child(i)->data(0, RoleWorking).toBool())
            return item->child(i);
    return nullptr;
}

void RtspDiscoveryDialog::updateButtons()
{
    Camera *cam = selectedCamera();
    QTreeWidgetItem *stream = selectedStreamItem();
    const bool canOpen = cam && cam->prober && stream;
    m_openBtn->setEnabled(canOpen);
    m_copyBtn->setEnabled(canOpen);
    m_reprobeBtn->setEnabled(cam && (cam->rtspConfirmed || !cam->onvifXAddrs.isEmpty()));
    m_loginBtn->setEnabled(cam != nullptr);
}

void RtspDiscoveryDialog::openSelected()
{
    Camera *cam = selectedCamera();
    QTreeWidgetItem *item = selectedStreamItem();
    if (!cam || !cam->prober || !item)
        return;
    DiscoveredStream s;
    s.pathAndQuery = item->data(0, RoleKey).toString();
    s.port = static_cast<quint16>(item->data(0, RolePort).toUInt());
    emit openUrlRequested(cam->prober->urlFor(s), QStringLiteral("%1 %2").arg(cameraLabel(*cam), item->text(ColName)));
}

void RtspDiscoveryDialog::copySelectedUrl()
{
    Camera *cam = selectedCamera();
    QTreeWidgetItem *item = selectedStreamItem();
    if (!cam || !cam->prober || !item)
        return;
    DiscoveredStream s;
    s.pathAndQuery = item->data(0, RoleKey).toString();
    s.port = static_cast<quint16>(item->data(0, RolePort).toUInt());
    QApplication::clipboard()->setText(cam->prober->urlFor(s));
}

void RtspDiscoveryDialog::reprobeSelected()
{
    if (Camera *cam = selectedCamera()) {
        if (m_onvifPorts.isEmpty()) {
            QString bad;
            parsePortList(m_onvifPortsEdit->text(), m_onvifPorts, bad);
        }
        if (cam->prober && cam->prober->state() == CameraProber::State::Probing) {
            cam->prober->disconnect(this);
            cam->prober->deleteLater();
            cam->prober = nullptr;
        }
        queueProbe(cam->key);
        refreshCameraItem(*cam);
    }
}

void RtspDiscoveryDialog::setLoginForSelected()
{
    Camera *cam = selectedCamera();
    if (!cam)
        return;
    const QString key = cam->key;

    QString user, pass, source;
    resolveLogin(*cam, user, pass, source);

    QDialog dlg(this);
    dlg.setWindowTitle(QStringLiteral("Login for %1").arg(cam->host));
    auto *form = new QFormLayout(&dlg);
    auto *userEdit = new QLineEdit(user);
    auto *passEdit = new QLineEdit(pass);
    passEdit->setEchoMode(QLineEdit::Password);
    form->addRow(QStringLiteral("Username:"), userEdit);
    form->addRow(QStringLiteral("Password:"), passEdit);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    form->addRow(buttons);
    connect(buttons, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    if (dlg.exec() != QDialog::Accepted)
        return;

    auto it = m_cameras.find(key); // the scan may have changed m_cameras while the dialog was open
    if (it == m_cameras.end())
        return;
    it->ownLogin = true;
    it->user = userEdit->text();
    it->pass = passEdit->text();
    reprobeSelected();
}
