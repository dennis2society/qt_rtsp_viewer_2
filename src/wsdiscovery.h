#pragma once

#include <QList>
#include <QObject>
#include <QSet>
#include <QString>
#include <QStringList>

class QUdpSocket;
class QTimer;

/// ONVIF WS-Discovery: multicasts a Probe for NetworkVideoTransmitter devices
/// on every active IPv4 interface and reports each camera that answers.
class WsDiscovery : public QObject
{
    Q_OBJECT

public:
    struct Device {
        QString host; // address the reply came from
        QStringList xaddrs; // ONVIF device service URLs
        QString name; // from onvif://www.onvif.org/name/... scope
        QString hardware; // from onvif://www.onvif.org/hardware/... scope
    };

    explicit WsDiscovery(QObject *parent = nullptr);
    ~WsDiscovery() override;

    void start(int durationMs = 3000);
    void stop();
    bool isRunning() const;

signals:
    void deviceFound(const WsDiscovery::Device &device);
    void finished();

private:
    void readPending(QUdpSocket *sock);

    QList<QUdpSocket *> m_sockets;
    QTimer *m_timer = nullptr;
    QSet<QString> m_seen;
};
