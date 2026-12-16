#include "rtspdescriber.h"

#include <QCryptographicHash>
#include <QMap>
#include <QRandomGenerator>
#include <QRegularExpression>
#include <QTcpSocket>
#include <QTimer>
#include <QUrl>

namespace
{
constexpr int kMaxReplyBytes = 256 * 1024;

QByteArray md5Hex(const QByteArray &data)
{
    return QCryptographicHash::hash(data, QCryptographicHash::Md5).toHex();
}

QByteArray sanitizeHeaderValue(const QString &s)
{
    QByteArray b = s.toUtf8();
    b.replace('\r', "").replace('\n', "").replace('"', "");
    return b;
}

QByteArray headerValue(const QByteArray &headers, const QByteArray &nameLower)
{
    for (const QByteArray &raw : headers.split('\n')) {
        const QByteArray line = raw.trimmed();
        if (line.size() > nameLower.size() && line.at(nameLower.size()) == ':' && line.left(nameLower.size()).toLower() == nameLower)
            return line.mid(nameLower.size() + 1).trimmed();
    }
    return {};
}

/// Pick the challenge to answer from all WWW-Authenticate headers: Digest (MD5) preferred, else Basic.
QByteArray selectChallenge(const QByteArray &headers)
{
    QByteArray basic;
    for (const QByteArray &raw : headers.split('\n')) {
        const QByteArray line = raw.trimmed();
        if (!line.toLower().startsWith("www-authenticate:"))
            continue;
        const QByteArray value = line.mid(17).trimmed();
        const QByteArray lower = value.toLower();
        if (lower.startsWith("digest")) {
            const QByteArray algo = QRegularExpression(QStringLiteral(R"(algorithm\s*=\s*"?([\w-]+))"), QRegularExpression::CaseInsensitiveOption)
                                        .match(QString::fromLatin1(value))
                                        .captured(1)
                                        .toUpper()
                                        .toLatin1();
            if (algo.isEmpty() || algo == "MD5")
                return value;
        } else if (lower.startsWith("basic")) {
            basic = value;
        }
    }
    return basic;
}
} // namespace

RtspDescriber::RtspDescriber(const QString &host, quint16 port, const QString &user, const QString &pass, int timeoutMs, QObject *parent)
    : QObject(parent)
    , m_host(host)
    , m_port(port)
    , m_user(user)
    , m_pass(pass)
    , m_timeoutMs(timeoutMs)
    , m_timer(new QTimer(this))
{
    m_timer->setSingleShot(true);
    connect(m_timer, &QTimer::timeout, this, [this]() {
        dropSocket();
        finishCurrent(-1, QStringLiteral("No response (timeout)"), {}, {});
    });
}

RtspDescriber::~RtspDescriber()
{
    if (m_sock)
        m_sock->disconnect(this);
}

QByteArray RtspDescriber::buildUri(const QString &host, quint16 port, const QString &pathAndQuery)
{
    QUrl url;
    url.setScheme(QStringLiteral("rtsp"));
    url.setHost(host);
    url.setPort(port);
    QString path = pathAndQuery.trimmed();
    const int q = path.indexOf(QLatin1Char('?'));
    if (q >= 0) {
        url.setQuery(path.mid(q + 1));
        path.truncate(q);
    }
    if (!path.startsWith(QLatin1Char('/')))
        path.prepend(QLatin1Char('/'));
    url.setPath(path);
    return url.toEncoded();
}

void RtspDescriber::describe(const QString &pathAndQuery)
{
    m_queue.enqueue(pathAndQuery);
    if (!m_busy)
        startNext();
}

void RtspDescriber::clearQueue()
{
    m_queue.clear();
}

bool RtspDescriber::isIdle() const
{
    return !m_busy && m_queue.isEmpty();
}

void RtspDescriber::startNext()
{
    if (m_queue.isEmpty()) {
        m_busy = false;
        emit idle();
        return;
    }
    m_busy = true;
    m_current = m_queue.dequeue();
    m_authRetried = false;
    sendCurrent();
}

void RtspDescriber::dropSocket()
{
    if (!m_sock)
        return;
    m_sock->disconnect(this);
    m_sock->abort();
    m_sock->deleteLater();
    m_sock = nullptr;
    m_buffer.clear();
}

QByteArray RtspDescriber::authorizationFor(const QByteArray &uri)
{
    if (m_challenge.isEmpty() || m_user.isEmpty())
        return {};
    const QByteArray u = sanitizeHeaderValue(m_user);
    const QByteArray p = m_pass.toUtf8();

    if (m_challenge.toLower().startsWith("basic"))
        return "Basic " + (u + ':' + p).toBase64();

    QMap<QByteArray, QByteArray> params;
    static const QRegularExpression re(QStringLiteral(R"re((\w+)\s*=\s*(?:"([^"]*)"|([^,\s]+)))re"));
    auto it = re.globalMatch(QString::fromLatin1(m_challenge.mid(6)));
    while (it.hasNext()) {
        const auto m = it.next();
        const QString val = m.captured(2).isNull() ? m.captured(3) : m.captured(2);
        params.insert(m.captured(1).toLower().toLatin1(), val.toLatin1());
    }
    const QByteArray realm = params.value("realm");
    const QByteArray nonce = params.value("nonce");
    if (nonce.isEmpty())
        return {};

    const QByteArray ha1 = md5Hex(u + ':' + realm + ':' + p);
    const QByteArray ha2 = md5Hex("DESCRIBE:" + uri);
    QByteArray header = "Digest username=\"" + u + "\", realm=\"" + realm + "\", nonce=\"" + nonce + "\", uri=\"" + uri + "\"";
    if (params.value("qop").split(',').contains("auth")) {
        const QByteArray nc = QByteArray::number(++m_nonceCount, 16).rightJustified(8, '0');
        const QByteArray cnonce = QByteArray::number(QRandomGenerator::global()->generate64(), 16);
        header +=
            ", qop=auth, nc=" + nc + ", cnonce=\"" + cnonce + "\", response=\"" + md5Hex(ha1 + ':' + nonce + ':' + nc + ':' + cnonce + ":auth:" + ha2) + "\"";
    } else {
        header += ", response=\"" + md5Hex(ha1 + ':' + nonce + ':' + ha2) + "\"";
    }
    if (params.contains("opaque"))
        header += ", opaque=\"" + params.value("opaque") + "\"";
    return header;
}

void RtspDescriber::sendCurrent()
{
    auto write = [this]() {
        const QByteArray uri = buildUri(m_host, m_port, m_current);
        const QByteArray auth = authorizationFor(uri);
        m_currentAuthSent = !auth.isEmpty();
        QByteArray req =
            "DESCRIBE " + uri + " RTSP/1.0\r\nCSeq: " + QByteArray::number(++m_cseq) + "\r\nAccept: application/sdp\r\nUser-Agent: QtRtspViewer\r\n";
        if (!auth.isEmpty())
            req += "Authorization: " + auth + "\r\n";
        req += "\r\n";
        m_buffer.clear();
        m_sock->write(req);
    };

    m_timer->start(m_timeoutMs);
    if (m_sock && m_sock->state() == QAbstractSocket::ConnectedState) {
        write();
        return;
    }

    dropSocket();
    m_gotReplyOnSocket = false;
    m_sock = new QTcpSocket(this);
    connect(m_sock, &QTcpSocket::connected, this, write);
    connect(m_sock, &QTcpSocket::readyRead, this, &RtspDescriber::onReadyRead);
    connect(m_sock, &QTcpSocket::disconnected, this, [this]() {
        const bool reused = m_gotReplyOnSocket;
        dropSocket();
        if (!m_busy || !m_timer->isActive())
            return;
        if (reused) {
            // Keep-alive connection went stale between requests: retry once on a fresh one.
            sendCurrent();
            return;
        }
        // Many cameras close the connection instead of answering 404 for unknown paths.
        finishCurrent(-2, QStringLiteral("Connection closed without reply"), {}, {});
    });
    connect(m_sock, &QTcpSocket::errorOccurred, this, [this](QAbstractSocket::SocketError err) {
        if (err == QAbstractSocket::RemoteHostClosedError)
            return; // handled by disconnected()
        const QString msg = m_sock ? m_sock->errorString() : QStringLiteral("Socket error");
        dropSocket();
        if (m_busy && m_timer->isActive())
            finishCurrent(-1, msg, {}, {});
    });
    m_sock->connectToHost(m_host, m_port);
}

void RtspDescriber::onReadyRead()
{
    if (!m_sock)
        return;
    m_buffer.append(m_sock->readAll());
    const int end = m_buffer.indexOf("\r\n\r\n");
    if (end < 0) {
        if (m_buffer.size() > kMaxReplyBytes) {
            dropSocket();
            finishCurrent(-1, QStringLiteral("Reply too large"), {}, {});
        }
        return;
    }
    const QByteArray headers = m_buffer.left(end);
    const int contentLength = headerValue(headers, "content-length").toInt();
    if (contentLength > kMaxReplyBytes) {
        dropSocket();
        finishCurrent(-1, QStringLiteral("Reply too large"), {}, {});
        return;
    }
    if (m_buffer.size() < end + 4 + contentLength)
        return; // wait for the body
    const QByteArray body = m_buffer.mid(end + 4, contentLength);
    m_buffer.clear();
    m_gotReplyOnSocket = true;

    const int eol = headers.indexOf("\r\n");
    const QByteArray statusLine = eol < 0 ? headers : headers.left(eol);
    if (!statusLine.startsWith("RTSP/")) {
        dropSocket();
        finishCurrent(-1, QStringLiteral("Not an RTSP reply"), headers, {});
        return;
    }
    const QList<QByteArray> parts = statusLine.split(' ');
    const int code = parts.size() > 1 ? parts.at(1).toInt() : -1;

    if (headerValue(headers, "connection").toLower() == "close")
        dropSocket();

    if (code == 401 && !m_user.isEmpty() && !m_authRetried) {
        const QByteArray challenge = selectChallenge(headers);
        if (!challenge.isEmpty()) {
            m_challenge = challenge;
            m_nonceCount = 0;
            m_authRetried = true;
            sendCurrent();
            return;
        }
    }
    finishCurrent(code, QString::fromLatin1(parts.mid(2).join(' ')), headers, body);
}

void RtspDescriber::finishCurrent(int code, const QString &message, const QByteArray &headers, const QByteArray &body)
{
    m_timer->stop();
    Result r;
    r.pathAndQuery = m_current;
    r.code = code;
    r.message = message;
    r.server = headerValue(headers, "server");
    r.body = body;
    r.authSent = m_currentAuthSent;
    emit described(r);
    // The slot may have cleared the queue or deleted us via deleteLater; both are safe here.
    startNext();
}
