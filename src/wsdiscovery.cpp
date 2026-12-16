#include "wsdiscovery.h"

#include <QHostAddress>
#include <QNetworkDatagram>
#include <QNetworkInterface>
#include <QTimer>
#include <QUdpSocket>
#include <QUrl>
#include <QUuid>
#include <QXmlStreamReader>

namespace
{
const QHostAddress kMulticastGroup(QStringLiteral("239.255.255.250"));
constexpr quint16 kDiscoveryPort = 3702;

QByteArray probeMessage()
{
    return QStringLiteral(
               "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
               "<e:Envelope xmlns:e=\"http://www.w3.org/2003/05/soap-envelope\""
               " xmlns:w=\"http://schemas.xmlsoap.org/ws/2004/08/addressing\""
               " xmlns:d=\"http://schemas.xmlsoap.org/ws/2005/04/discovery\""
               " xmlns:dn=\"http://www.onvif.org/ver10/network/wsdl\">"
               "<e:Header>"
               "<w:MessageID>uuid:%1</w:MessageID>"
               "<w:To e:mustUnderstand=\"true\">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>"
               "<w:Action e:mustUnderstand=\"true\">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>"
               "</e:Header>"
               "<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>"
               "</e:Envelope>")
        .arg(QUuid::createUuid().toString(QUuid::WithoutBraces))
        .toUtf8();
}

QString scopeValue(const QStringList &scopes, const QString &key)
{
    const QString prefix = QStringLiteral("onvif://www.onvif.org/") + key + QLatin1Char('/');
    for (const QString &s : scopes)
        if (s.startsWith(prefix, Qt::CaseInsensitive))
            return QUrl::fromPercentEncoding(s.mid(prefix.size()).toUtf8());
    return {};
}
} // namespace

WsDiscovery::WsDiscovery(QObject *parent)
    : QObject(parent)
    , m_timer(new QTimer(this))
{
    m_timer->setSingleShot(true);
    connect(m_timer, &QTimer::timeout, this, [this]() {
        stop();
        emit finished();
    });
}

WsDiscovery::~WsDiscovery()
{
    stop();
}

bool WsDiscovery::isRunning() const
{
    return m_timer->isActive();
}

void WsDiscovery::start(int durationMs)
{
    stop();
    m_seen.clear();
    const QByteArray msg = probeMessage();

    // One socket per interface: a single socket would only multicast on the default route.
    const auto ifaces = QNetworkInterface::allInterfaces();
    for (const QNetworkInterface &iface : ifaces) {
        const auto flags = iface.flags();
        if (!(flags & QNetworkInterface::IsUp) || !(flags & QNetworkInterface::IsRunning) || !(flags & QNetworkInterface::CanMulticast)
            || (flags & QNetworkInterface::IsLoopBack))
            continue;
        for (const QNetworkAddressEntry &entry : iface.addressEntries()) {
            if (entry.ip().protocol() != QAbstractSocket::IPv4Protocol)
                continue;
            auto *sock = new QUdpSocket(this);
            if (!sock->bind(entry.ip(), 0)) {
                delete sock;
                continue;
            }
            sock->setMulticastInterface(iface);
            connect(sock, &QUdpSocket::readyRead, this, [this, sock]() {
                readPending(sock);
            });
            sock->writeDatagram(msg, kMulticastGroup, kDiscoveryPort);
            m_sockets.append(sock);
        }
    }
    m_timer->start(durationMs);
}

void WsDiscovery::stop()
{
    m_timer->stop();
    for (QUdpSocket *s : std::as_const(m_sockets)) {
        s->disconnect(this);
        s->close();
        s->deleteLater();
    }
    m_sockets.clear();
}

void WsDiscovery::readPending(QUdpSocket *sock)
{
    while (sock->hasPendingDatagrams()) {
        const QNetworkDatagram dg = sock->receiveDatagram(65536);
        QXmlStreamReader xml(dg.data());
        QStringList xaddrs, scopes;
        QString types;
        bool isMatch = false;
        while (!xml.atEnd()) {
            xml.readNext();
            if (!xml.isStartElement())
                continue;
            const auto name = xml.name();
            if (name == QLatin1String("ProbeMatch"))
                isMatch = true;
            else if (name == QLatin1String("Types"))
                types = xml.readElementText();
            else if (name == QLatin1String("XAddrs"))
                xaddrs = xml.readElementText().split(QLatin1Char(' '), Qt::SkipEmptyParts);
            else if (name == QLatin1String("Scopes"))
                scopes = xml.readElementText().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        }
        // Other WS-Discovery devices (NAS, printers, PCs) answer too; keep only ONVIF video devices.
        if (!isMatch || (!types.contains(QLatin1String("NetworkVideoTransmitter")) && !types.contains(QLatin1String("Device"))))
            continue;
        QStringList onvifAddrs;
        for (const QString &x : std::as_const(xaddrs))
            if (x.contains(QLatin1String("/onvif/"), Qt::CaseInsensitive))
                onvifAddrs.append(x);
        if (onvifAddrs.isEmpty())
            continue;

        QHostAddress from = dg.senderAddress();
        bool ok = false;
        const quint32 v4 = from.toIPv4Address(&ok);
        const QString host = ok ? QHostAddress(v4).toString() : from.toString();
        if (m_seen.contains(host))
            continue;
        m_seen.insert(host);

        Device d;
        d.host = host;
        d.xaddrs = onvifAddrs;
        d.name = scopeValue(scopes, QStringLiteral("name"));
        d.hardware = scopeValue(scopes, QStringLiteral("hardware"));
        emit deviceFound(d);
    }
}
