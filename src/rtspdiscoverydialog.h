#pragma once

#include "cameraprober.h"
#include "wsdiscovery.h"

#include <QDialog>
#include <QHash>
#include <QList>
#include <QPointer>
#include <QStringList>

class QCheckBox;
class QLabel;
class QLineEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTcpSocket;
class QTreeWidget;
class QTreeWidgetItem;

/// Finds RTSP cameras and lists every stream each one offers.
///
/// Cameras are found by an IPv4 range scan (TCP connect + RTSP OPTIONS) and,
/// in parallel, by ONVIF WS-Discovery. Each camera is then examined by a
/// CameraProber (ONVIF profiles, RTSP DESCRIBE/SDP, optional FFmpeg probe)
/// and shown as a tree: camera -> streams with codec, resolution, FPS and URL.
class RtspDiscoveryDialog : public QDialog
{
    Q_OBJECT

public:
    explicit RtspDiscoveryDialog(QWidget *parent = nullptr);
    ~RtspDiscoveryDialog() override;

signals:
    void openUrlRequested(const QString &url, const QString &cameraName);

private slots:
    void startScan();
    void stopScan();
    void openSelected();
    void copySelectedUrl();
    void reprobeSelected();
    void setLoginForSelected();
    void updateButtons();

private:
    struct Target {
        quint32 ip;
        quint16 port;
    };

    struct Camera {
        QString key; // "host:port"
        QString host;
        quint16 port = 554;
        bool rtspConfirmed = false;
        QString server; // from OPTIONS
        QStringList onvifXAddrs; // from WS-Discovery
        QString model; // WS-Discovery hardware / name
        bool ownLogin = false; // set via "Set Login…"
        QString user;
        QString pass;
        QTreeWidgetItem *item = nullptr;
        QPointer<CameraProber> prober;
    };

    // Range scan
    void prefillLocalSubnet();
    void launchProbes();
    void startProbe(const Target &t);
    void finishProbe(QTcpSocket *sock, bool open, const QByteArray &reply);
    void setScanning(bool scanning);
    void updateScanStatus();

    // Cameras / streams
    Camera &cameraFor(const QString &host, quint16 port);
    void onWsDevice(const WsDiscovery::Device &d);
    void queueProbe(const QString &key);
    void launchCameraProbes();
    void onStreamUpdated(const QString &key, const DiscoveredStream &s);
    void onProberState(const QString &key);
    void refreshCameraItem(const Camera &cam);
    int activeCameraProbes() const;

    void resolveLogin(const Camera &cam, QString &user, QString &pass, QString &source) const;
    QStringList knownPathsFor(const QString &host) const;

    // Selection helpers
    Camera *selectedCamera();
    QTreeWidgetItem *selectedStreamItem(); // a child item, or the first working child of a selected camera
    QString cameraLabel(const Camera &cam) const;

    QLineEdit *m_startIpEdit = nullptr;
    QLineEdit *m_endIpEdit = nullptr;
    QLineEdit *m_portsEdit = nullptr;
    QLineEdit *m_onvifPortsEdit = nullptr;
    QSpinBox *m_timeoutSpin = nullptr;
    QSpinBox *m_parallelSpin = nullptr;
    QCheckBox *m_wsDiscoveryCheck = nullptr;
    QCheckBox *m_deepProbeCheck = nullptr;
    QLineEdit *m_pathEdit = nullptr;
    QLineEdit *m_userEdit = nullptr;
    QLineEdit *m_passEdit = nullptr;
    QPushButton *m_scanBtn = nullptr;
    QPushButton *m_stopBtn = nullptr;
    QPushButton *m_openBtn = nullptr;
    QPushButton *m_copyBtn = nullptr;
    QPushButton *m_reprobeBtn = nullptr;
    QPushButton *m_loginBtn = nullptr;
    QProgressBar *m_progress = nullptr;
    QLabel *m_statusLabel = nullptr;
    QTreeWidget *m_tree = nullptr;

    WsDiscovery *m_wsd = nullptr;
    QHash<QString, Camera> m_cameras;
    QStringList m_probeQueue; // camera keys waiting for a CameraProber
    QList<quint16> m_onvifPorts;

    QList<Target> m_targets;
    int m_nextTarget = 0;
    int m_active = 0;
    int m_done = 0;
    bool m_scanning = false;
};
