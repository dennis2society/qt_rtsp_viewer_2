#pragma once

#include <QByteArray>
#include <QObject>
#include <QQueue>
#include <QString>

class QTcpSocket;
class QTimer;

/// Sends RTSP DESCRIBE requests to one host, one after another, over a
/// kept-alive TCP connection (reconnecting when the camera closes it).
/// Handles Basic and Digest (MD5) authentication and reuses the last
/// challenge pre-emptively, so a login costs one extra round trip per
/// camera instead of one per URL.
class RtspDescriber : public QObject
{
    Q_OBJECT

public:
    struct Result {
        QString pathAndQuery;
        int code = 0; // RTSP status; <0 = transport problem (see message)
        QString message;
        QByteArray server; // "Server:" header, if any
        QByteArray body; // SDP for code 200
        bool authSent = false;
    };

    RtspDescriber(const QString &host, quint16 port, const QString &user, const QString &pass, int timeoutMs, QObject *parent = nullptr);
    ~RtspDescriber() override;

    /// Queue a DESCRIBE for this path ("/stream1", "/cam?x=1", ...).
    void describe(const QString &pathAndQuery);
    /// Drop everything still queued (the current request still completes).
    void clearQueue();
    bool isIdle() const;

    static QByteArray buildUri(const QString &host, quint16 port, const QString &pathAndQuery);

signals:
    void described(const RtspDescriber::Result &result);
    void idle();

private:
    void startNext();
    void sendCurrent();
    void onReadyRead();
    void finishCurrent(int code, const QString &message, const QByteArray &headers, const QByteArray &body);
    QByteArray authorizationFor(const QByteArray &uri);
    void dropSocket();

    QString m_host;
    quint16 m_port;
    QString m_user;
    QString m_pass;
    int m_timeoutMs;

    QTcpSocket *m_sock = nullptr;
    QTimer *m_timer = nullptr;
    QByteArray m_buffer;
    QQueue<QString> m_queue;
    QString m_current;
    bool m_busy = false;
    bool m_authRetried = false;
    bool m_currentAuthSent = false;
    bool m_gotReplyOnSocket = false;
    int m_cseq = 0;

    // Last authentication challenge (reused for later requests)
    QByteArray m_challenge;
    quint32 m_nonceCount = 0;
};
