import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { trackPosition } from "../lib/format";
import { fixture } from "./fixture";

beforeAll(() => {
  class IO { observe() {} unobserve() {} disconnect() {} takeRecords() { return []; } }
  (globalThis as unknown as { IntersectionObserver: unknown }).IntersectionObserver = IO;
});
afterEach(() => vi.restoreAllMocks());

describe("dashboard", () => {
  it("shows a skeleton, then the results", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify(fixture)));
    render(<App />);
    expect(screen.getAllByLabelText("Loading results").length).toBeGreaterThan(0);
    await waitFor(() => expect(screen.getByText(/Act when it's certain/)).toBeTruthy());
    expect(screen.getByText("moja paczka zaginęła")).toBeTruthy();
    expect(screen.getByText("Refunded")).toBeTruthy();
    expect(screen.getByText("Four designs, one month")).toBeTruthy();
  });

  it("explains a failed load and retries", async () => {
    const spy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("", { status: 404 })).mockResolvedValue(new Response(JSON.stringify(fixture)));
    render(<App />);
    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    fireEvent.click(screen.getByText("Try again"));
    await waitFor(() => expect(screen.getByText(/Act when it's certain/)).toBeTruthy());
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("shows an empty state when there are no replays", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ ...fixture, stories: [] })));
    render(<App />);
    await waitFor(() => expect(screen.getByText("No replays yet")).toBeTruthy());
  });
});

describe("gate track", () => {
  it("clamps probabilities to the track", () => {
    expect(trackPosition(0.5)).toBe(50);
    expect(trackPosition(1.4)).toBe(100);
    expect(trackPosition(-1)).toBe(0);
  });
});
