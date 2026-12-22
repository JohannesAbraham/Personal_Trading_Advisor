import type { Time } from "lightweight-charts";

const istCrosshairFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  day: "2-digit",
  month: "short",
  year: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const istTimeFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const istDayFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  day: "2-digit",
  month: "short",
});

const istMonthFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  month: "short",
});

const istYearFormatter = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kolkata",
  year: "numeric",
});

export function formatIstCrosshairTime(time: Time): string {
  if (typeof time === "number") {
    return `${istCrosshairFormatter.format(new Date(time * 1000))} IST`;
  }
  if (typeof time === "string") {
    return time;
  }
  const mm = String(time.month).padStart(2, "0");
  const dd = String(time.day).padStart(2, "0");
  return `${time.year}-${mm}-${dd}`;
}

export function formatIstTickMark(time: Time, tickMarkType: number): string | null {
  if (typeof time !== "number") {
    return null;
  }
  const d = new Date(time * 1000);
  if (tickMarkType === 0) return istYearFormatter.format(d);
  if (tickMarkType === 1) return istMonthFormatter.format(d);
  if (tickMarkType === 2) return istDayFormatter.format(d);
  return istTimeFormatter.format(d);
}
