#pragma once

#include "mediainfo.h"

#include <QObject>
#include <QString>

#ifdef HAVE_FFMPEG
#include <atomic>
#include <thread>
#else
class QProcess;
#endif

/// Opens an RTSP stream briefly and reads its real codec, resolution and
/// frame rate from the first packets. Uses libavformat when available,
/// otherwise the ffprobe binary (next to the executable or in PATH).
/// Single-use: create, call start(), wait for finished().
class StreamProbe : public QObject
{
    Q_OBJECT

public:
    explicit StreamProbe(QObject *parent = nullptr);
    ~StreamProbe() override;

    void start(const QString &url, int timeoutMs);

signals:
    void finished(const VideoFormat &format, const QString &error);

private:
#ifdef HAVE_FFMPEG
    std::thread m_thread;
    std::atomic<bool> m_stop{false};
#else
    QProcess *m_process = nullptr;
#endif
};
